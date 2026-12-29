import math
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.attention import CausalSelfAttention, precompute_rope_freqs
from model.config import ModelConfig
from model.mlp import MLP

HookFn = Callable[[torch.Tensor], torch.Tensor]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


def make_norm(config: ModelConfig) -> nn.Module:
    if config.norm_type == "rmsnorm":
        return RMSNorm(config.d_model)
    return nn.LayerNorm(config.d_model)


def build_doc_causal_mask(input_ids: torch.Tensor, eos_token_id: int) -> torch.Tensor:
    """Build a (B, 1, T, T) boolean causal mask that prevents attending across EOS boundaries.

    Every token attends only to previous tokens (including itself) within the same story.
    """
    B, T = input_ids.shape
    device = input_ids.device
    is_eos = input_ids == eos_token_id
    doc_ids = torch.zeros_like(input_ids)
    if T > 1:
        doc_ids[:, 1:] = torch.cumsum(is_eos[:, :-1].to(torch.long), dim=-1)
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=device))
    return (same_doc & causal).unsqueeze(1)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.ln_1 = make_norm(config)
        self.attn = CausalSelfAttention(config, layer_idx)
        self.ln_2 = make_norm(config)
        self.mlp = MLP(config, layer_idx)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        cache: Optional[dict[str, torch.Tensor]] = None,
        hooks: Optional[dict[str, HookFn]] = None,
    ) -> torch.Tensor:
        pre_key = f"resid_pre.{self.layer_idx}"
        mid_key = f"resid_mid.{self.layer_idx}"
        post_key = f"resid_post.{self.layer_idx}"

        if hooks is not None and pre_key in hooks:
            x = hooks[pre_key](x)
        if cache is not None:
            cache[pre_key] = x.detach()

        x = x + self.attn(
            self.ln_1(x),
            attn_mask=attn_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            cache=cache,
            hooks=hooks,
        )
        if hooks is not None and mid_key in hooks:
            x = hooks[mid_key](x)
        if cache is not None:
            cache[mid_key] = x.detach()

        x = x + self.mlp(self.ln_2(x), cache=cache, hooks=hooks)
        if hooks is not None and post_key in hooks:
            x = hooks[post_key](x)
        if cache is not None:
            cache[post_key] = x.detach()

        return x


class TinyLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb: Optional[nn.Embedding] = (
            nn.Embedding(config.seq_len, config.d_model)
            if config.pos_emb_type == "learned"
            else None
        )
        self.emb_dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

        self.blocks = nn.ModuleList(
            [TransformerBlock(config, i) for i in range(config.n_layer)]
        )
        self.ln_f = make_norm(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2.0 * config.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.fc_out.weight, mean=0.0, std=resid_std)

        self.register_buffer(
            "_pos_ids",
            torch.arange(config.seq_len, dtype=torch.long),
            persistent=False,
        )
        if config.pos_emb_type == "rope":
            cos, sin = precompute_rope_freqs(config.d_head, config.seq_len, config.rope_theta)
            self.register_buffer("_rope_cos", cos, persistent=False)
            self.register_buffer("_rope_sin", sin, persistent=False)
        else:
            self._rope_cos = None
            self._rope_sin = None

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def num_parameters(self, non_embedding: bool = False) -> int:
        seen = set()
        total = 0
        for p in self.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
        if non_embedding:
            total -= self.tok_emb.weight.numel()
            if self.pos_emb is not None:
                total -= self.pos_emb.weight.numel()
        return total

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        doc_masking: bool = False,
        cache: Optional[dict[str, torch.Tensor]] = None,
        hooks: Optional[dict[str, HookFn]] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = input_ids.shape
        if T > self.config.seq_len:
            raise ValueError(f"Sequence length {T} exceeds max seq_len {self.config.seq_len}")

        if attn_mask is None and doc_masking:
            attn_mask = build_doc_causal_mask(input_ids, self.config.eos_token_id)

        x = self.tok_emb(input_ids)
        if self.pos_emb is not None:
            pos = self._pos_ids[:T].unsqueeze(0)
            x = x + self.pos_emb(pos)
        x = self.emb_dropout(x)

        for block in self.blocks:
            x = block(
                x,
                attn_mask=attn_mask,
                rope_cos=self._rope_cos,
                rope_sin=self._rope_sin,
                cache=cache,
                hooks=hooks,
            )

        x = self.ln_f(x)
        if cache is not None:
            cache["resid_final"] = x.detach()

        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        stop_on_eos: bool = True,
    ) -> torch.Tensor:
        self.eval()
        idx = input_ids
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.seq_len :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if temperature <= 0.0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if stop_on_eos and (next_id == self.config.eos_token_id).all():
                break
        return idx

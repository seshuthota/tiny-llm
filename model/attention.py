import math
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import ModelConfig

HookFn = Callable[[torch.Tensor], torch.Tensor]


def precompute_rope_freqs(
    d_head: int, seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
    t = torch.arange(seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)  # (seq_len, d_head // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    # x: (B, n_head, T, d_head); cos/sin: (T, d_head // 2)
    T = x.shape[2]
    c = cos[:T].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    s = sin[:T].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.d_model = config.d_model
        self.d_head = config.d_head
        self.dropout = config.dropout
        self.use_rope = config.pos_emb_type == "rope"

        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=config.use_bias)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=config.use_bias)
        self.resid_dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        cache: Optional[dict[str, torch.Tensor]] = None,
        hooks: Optional[dict[str, HookFn]] = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(C, dim=-1)

        # (B, n_head, T, d_head)
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)

        if self.use_rope and rope_cos is not None and rope_sin is not None:
            q = apply_rotary_emb(q, rope_cos, rope_sin)
            k = apply_rotary_emb(k, rope_cos, rope_sin)

        pattern_key = f"attn_pattern.{self.layer_idx}"
        z_key = f"attn_z.{self.layer_idx}"
        need_pattern = (cache is not None) or (hooks is not None and pattern_key in hooks)

        if not need_pattern:
            drop_p = self.dropout if self.training else 0.0
            if attn_mask is not None:
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
                )
            else:
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=True
                )
        else:
            scale = 1.0 / math.sqrt(self.d_head)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            else:
                causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
                scores = scores.masked_fill(~causal, float("-inf"))
            attn_pattern = F.softmax(scores, dim=-1)
            if hooks is not None and pattern_key in hooks:
                attn_pattern = hooks[pattern_key](attn_pattern)
            if cache is not None:
                cache[pattern_key] = attn_pattern.detach()
            if self.training and self.dropout > 0.0:
                attn_pattern = F.dropout(attn_pattern, p=self.dropout, training=True)
            y = torch.matmul(attn_pattern, v)

        z = y.transpose(1, 2).contiguous()
        if hooks is not None and z_key in hooks:
            z = hooks[z_key](z)
        if cache is not None:
            cache[z_key] = z.detach()

        out = self.out_proj(z.view(B, T, C))
        return self.resid_dropout(out)

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import ModelConfig

HookFn = Callable[[torch.Tensor], torch.Tensor]


class MLP(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.mlp_type = config.mlp_type

        if self.mlp_type == "swiglu":
            self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=config.use_bias)
            self.w_up = nn.Linear(config.d_model, config.d_ff, bias=config.use_bias)
        else:
            self.fc_in = nn.Linear(config.d_model, config.d_ff, bias=config.use_bias)

        self.fc_out = nn.Linear(config.d_ff, config.d_model, bias=config.use_bias)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[dict[str, torch.Tensor]] = None,
        hooks: Optional[dict[str, HookFn]] = None,
    ) -> torch.Tensor:
        pre_key = f"mlp_pre.{self.layer_idx}"
        post_key = f"mlp_post.{self.layer_idx}"

        if self.mlp_type == "swiglu":
            gate_pre = self.w_gate(x)
            if hooks is not None and pre_key in hooks:
                gate_pre = hooks[pre_key](gate_pre)
            if cache is not None:
                cache[pre_key] = gate_pre.detach()

            h = F.silu(gate_pre) * self.w_up(x)
        else:
            h = self.fc_in(x)
            if hooks is not None and pre_key in hooks:
                h = hooks[pre_key](h)
            if cache is not None:
                cache[pre_key] = h.detach()

            h = F.gelu(h, approximate="tanh")

        if hooks is not None and post_key in hooks:
            h = hooks[post_key](h)
        if cache is not None:
            cache[post_key] = h.detach()

        return self.dropout(self.fc_out(h))

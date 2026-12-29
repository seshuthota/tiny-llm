from dataclasses import dataclass
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 10000
    n_layer: int = 8
    d_model: int = 256
    n_head: int = 8
    d_ff: int = 1024
    seq_len: int = 256
    dropout: float = 0.0
    tie_embeddings: bool = True
    eos_token_id: int = 0
    norm_type: str = "layernorm"   # "layernorm" | "rmsnorm"
    pos_emb_type: str = "learned"  # "learned" | "rope"
    mlp_type: str = "gelu"         # "gelu" | "swiglu"
    rope_theta: float = 10000.0
    use_bias: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )
        if self.pos_emb_type == "rope" and self.d_head % 2 != 0:
            raise ValueError(f"d_head ({self.d_head}) must be even for RoPE")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_head

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "ModelConfig":
        valid = {k: v for k, v in cfg.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

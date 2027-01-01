from dataclasses import dataclass
from typing import Optional


@dataclass
class GemmaZeroConfig:
    # Architecture
    vocab_size: int = 50257        # GPT-2 tokenizer
    hidden_size: int = 768
    intermediate_size: int = 3072  # GeGLU width (4x hidden)
    num_hidden_layers: int = 6

    # Attention
    num_attention_heads: int = 6   # 6 heads x 128 dims = 768
    num_key_value_heads: int = 2   # grouped-query attention: 3 query heads share each key/value head
    head_dim: int = 128

    # Context and stability
    max_position_embeddings: int = 1024
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    # Gemma 3 interleaves local (sliding-window) and global attention layers: every
    # `sliding_window_pattern`-th layer is global, the others see the last `sliding_window` tokens.
    sliding_window: int = 512
    sliding_window_pattern: int = 6
    final_logit_softcapping: Optional[float] = 30.0  # Gemma 2; None disables it

    def __post_init__(self):
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
        if self.vocab_size > 65535:
            raise ValueError("token files are stored as uint16; vocab_size must fit")

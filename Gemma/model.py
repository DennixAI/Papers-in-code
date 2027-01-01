import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from config import GemmaZeroConfig
from modules import GemmaRMSNorm, GemmaRotaryEmbedding, apply_rotary_pos_emb


class GemmaAttention(nn.Module):
    def __init__(self, config: GemmaZeroConfig, layer_idx: int):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        # Gemma 3 pattern: local sliding-window layers, with every Nth layer global.
        self.is_sliding = (layer_idx + 1) % config.sliding_window_pattern != 0

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

        # Gemma 3 QK-norm: normalize each query and key head before the dot product.
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden_states, cos, sin, sliding_mask=None):
        bsz, q_len, _ = hidden_states.size()
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos.to(q.dtype), sin.to(q.dtype))

        k = k.repeat_interleave(self.num_key_value_groups, dim=1)
        v = v.repeat_interleave(self.num_key_value_groups, dim=1)

        if self.is_sliding and sliding_mask is not None:
            attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=sliding_mask)
        else:
            attn_output = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        return self.o_proj(attn_output)


class GemmaMLP(nn.Module):
    """GeGLU feed-forward block with Gemma's tanh-approximated GELU."""

    def __init__(self, config: GemmaZeroConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


class GemmaBlock(nn.Module):
    """Gemma 2/3 block: RMSNorm both before and after attention and after the feed-forward."""

    def __init__(self, config: GemmaZeroConfig, layer_idx: int):
        super().__init__()
        eps = config.rms_norm_eps
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=eps)
        self.self_attn = GemmaAttention(config, layer_idx)
        self.post_attention_layernorm = GemmaRMSNorm(config.hidden_size, eps=eps)
        self.pre_feedforward_layernorm = GemmaRMSNorm(config.hidden_size, eps=eps)
        self.mlp = GemmaMLP(config)
        self.post_feedforward_layernorm = GemmaRMSNorm(config.hidden_size, eps=eps)

    def forward(self, x, cos, sin, sliding_mask=None):
        x = x + self.post_attention_layernorm(self.self_attn(self.input_layernorm(x), cos, sin, sliding_mask))
        return x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))


class GemmaZeroModel(nn.Module):
    def __init__(self, config: GemmaZeroConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([GemmaBlock(config, i) for i in range(config.num_hidden_layers)])
        self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = GemmaRotaryEmbedding(config.head_dim, config.max_position_embeddings, config.rope_theta)
        self.embed_scale = math.sqrt(config.hidden_size)
        self.gradient_checkpointing = False
        self.apply(self._init_weights)

    def gradient_checkpointing_enable(self):
        self.gradient_checkpointing = True

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def _sliding_mask(self, seq_len, device):
        window = self.config.sliding_window
        if not window or seq_len <= window:
            return None  # the window covers the whole sequence: plain causal attention
        i = torch.arange(seq_len, device=device)
        distance = i[:, None] - i[None, :]
        return (distance >= 0) & (distance < window)  # True = may attend

    def forward(self, input_ids):
        seq_len = input_ids.shape[1]
        x = self.embed_tokens(input_ids)
        x = x * torch.tensor(self.embed_scale, dtype=x.dtype, device=x.device)
        cos, sin = self.rotary_emb(seq_len, torch.float32)
        sliding_mask = self._sliding_mask(seq_len, input_ids.device)
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x, cos, sin, sliding_mask, use_reentrant=False)
            else:
                x = layer(x, cos, sin, sliding_mask)
        x = self.norm(x)
        logits = F.linear(x, self.embed_tokens.weight)  # tied input/output embeddings
        cap = self.config.final_logit_softcapping
        if cap:
            logits = torch.tanh(logits / cap) * cap
        return logits

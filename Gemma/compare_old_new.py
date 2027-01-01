"""Score the old GemmaZero (original code, checkpoint-20000) and the new model on the same
TinyStories validation stories, then generate samples from both with the same prompts."""
import json
import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from data import EOS_TOKEN_ID
from inference import DEFAULT_PROMPTS, generate, load_model

device = "cuda" if torch.cuda.is_available() else "cpu"
NEW_WEIGHTS = sys.argv[1] if len(sys.argv) > 1 else "runs/model_weights.pth"
MAX_STORIES = int(sys.argv[2]) if len(sys.argv) > 2 else None


# ---- The original architecture, copied unchanged (including its bugs) so the old weights load. ----
class OldRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_float = x.float()
        x_float = x_float * torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x_float * self.weight.float()).type_as(x) + 1.0


class OldRotary(nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)), persistent=False)

    def forward(self, x, seq_len):
        t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        emb = torch.cat([torch.outer(t, self.inv_freq)] * 2, dim=-1)
        return emb.cos(), emb.sin()


def old_rope(q, k, cos, sin):
    rot = lambda x: torch.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), dim=-1)
    return q * cos + rot(q) * sin, k * cos + rot(k) * sin


class OldAttention(nn.Module):
    def __init__(self, hidden=768, heads=6, kv_heads=2, head_dim=128):
        super().__init__()
        self.h, self.kv, self.d = heads, kv_heads, head_dim
        self.q_proj = nn.Linear(hidden, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, hidden, bias=False)
        self.rotary_emb = OldRotary(head_dim)
        self.q_norm, self.k_norm = OldRMSNorm(head_dim), OldRMSNorm(head_dim)

    def forward(self, x):
        b, n, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, n, self.h, self.d)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, n, self.kv, self.d)).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.kv, self.d).transpose(1, 2)
        cos, sin = self.rotary_emb(v, n)
        q, k = old_rope(q, k, cos, sin)
        k = k.repeat_interleave(self.h // self.kv, dim=1)
        v = v.repeat_interleave(self.h // self.kv, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, -1))


class OldBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = OldRMSNorm(768)
        self.self_attn = OldAttention()
        self.post_attention_layernorm = OldRMSNorm(768)
        self.mlp = nn.Sequential(nn.Linear(768, 3072, bias=False), nn.Linear(768, 3072, bias=False),
                                 nn.Linear(3072, 768, bias=False))
        self.mlp_gate, self.mlp_up, self.mlp_down = self.mlp[0], self.mlp[1], self.mlp[2]

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        h = self.post_attention_layernorm(x)
        return x + self.mlp_down(F.gelu(self.mlp_gate(h)) * self.mlp_up(h))


class OldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(50257, 768)
        self.layers = nn.ModuleList([OldBlock() for _ in range(6)])
        self.norm = OldRMSNorm(768)
        self.config = type("C", (), {"max_position_embeddings": 1024})()

    def forward(self, ids):
        x = self.embed_tokens(ids) * math.sqrt(768)
        for layer in self.layers:
            x = layer(x)
        logits = self.norm(x) @ self.embed_tokens.weight.t()
        return torch.tanh(logits / 30.0) * 30.0


def load_old_model():
    path = hf_hub_download("denniryad/GemmaZero", "checkpoint-20000/pytorch_model.bin")
    state = torch.load(path, map_location="cpu", weights_only=False)
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model = OldModel()
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def story_loss(model, stories, eos_prefix, batch_size=16):
    """Mean loss over story tokens 2..n (each predicted from the tokens before it in the same story).
    The old model never saw an end-of-text token, so it reads the story alone; the new model was
    trained on stories that follow an end-of-text token, so it gets that token first. Both predict
    exactly the same tokens."""
    order = sorted(range(len(stories)), key=lambda i: len(stories[i]))
    total, count = 0.0, 0
    for start in range(0, len(order), batch_size):
        rows = [stories[i][:1023] for i in order[start:start + batch_size]]
        rows = [r for r in rows if len(r) >= 2]
        if not rows:
            continue
        prefix = [EOS_TOKEN_ID] if eos_prefix else []
        inputs = [prefix + r[:-1] for r in rows]
        width = max(len(r) for r in inputs)
        x = torch.full((len(rows), width), EOS_TOKEN_ID, dtype=torch.long)
        y = torch.full((len(rows), width), -100, dtype=torch.long)
        for j, (inp, r) in enumerate(zip(inputs, rows)):
            x[j, :len(inp)] = torch.tensor(inp)
            targets = r[1:]  # story tokens 2..n
            offset = len(prefix)  # logits at position offset + t predict r[t + 1]
            y[j, offset:offset + len(targets)] = torch.tensor(targets)
        x, y = x.to(device), y.to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(x)
        total += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                                 ignore_index=-100, reduction="sum").item()
        count += int((y != -100).sum())
    return total / count, count


@torch.no_grad()
def old_generate(model, tokenizer, prompt, max_new_tokens=200, temperature=0.8, top_k=50):
    ids = torch.tensor([tokenizer(prompt)["input_ids"]], device=device)
    for _ in range(max_new_tokens):
        logits = model(ids)[:, -1, :].float() / temperature
        logits[logits < torch.topk(logits, top_k).values[:, [-1]]] = -float("inf")
        next_token = torch.multinomial(F.softmax(logits, dim=-1), 1)
        if next_token.item() == EOS_TOKEN_ID:
            break
        ids = torch.cat([ids, next_token], dim=1)
    return tokenizer.decode(ids[0])


def main():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.model_max_length = 10**9
    texts = [t.strip() for t in load_dataset("roneneldan/TinyStories", split="validation")["text"] if t.strip()]
    if MAX_STORIES:
        texts = texts[:MAX_STORIES]
    stories = tokenizer(texts)["input_ids"]
    results = {"stories": len(stories)}
    for name, model, eos_prefix in (("old", load_old_model(), False), ("new", load_model(NEW_WEIGHTS, device), True)):
        loss, count = story_loss(model, stories, eos_prefix)
        results[name] = {"loss": loss, "perplexity": math.exp(loss), "tokens": count}
        print(f"{name}: loss {loss:.4f}, perplexity {math.exp(loss):.2f} over {count:,} tokens", flush=True)
        samples = []
        for i, prompt in enumerate(DEFAULT_PROMPTS):
            torch.manual_seed(i)
            text = old_generate(model, tokenizer, prompt) if name == "old" else generate(model, tokenizer, prompt, device=device)
            samples.append(text)
        results[name]["samples"] = samples
        del model
        torch.cuda.empty_cache() if device == "cuda" else None
    with open("comparison.json", "w") as stream:
        json.dump(results, stream, indent=2)
    for name in ("old", "new"):
        print(f"\n===== {name} model samples =====")
        for text in results[name]["samples"]:
            print(f"---\n{text}")


if __name__ == "__main__":
    main()

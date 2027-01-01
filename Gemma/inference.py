"""Generate stories with a trained GemmaZero model.

python inference.py --weights runs/model_weights.pth
python inference.py --weights runs/model_weights.pth --prompt "Once upon a time, a cat"
"""
import argparse

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from config import GemmaZeroConfig
from data import EOS_TOKEN_ID
from model import GemmaZeroModel

DEFAULT_PROMPTS = [
    "Once upon a time, there was a little dog named",
    "The girl wanted to buy a balloon but",
    "In the dark forest, a big bear",
]


def load_model(weights_path, device):
    saved = torch.load(weights_path, map_location="cpu", weights_only=False)
    if "model_config" in saved:
        config, state_dict = GemmaZeroConfig(**saved["model_config"]), saved["model"]
    else:  # full training checkpoint
        config, state_dict = GemmaZeroConfig(**saved["config"]["model"]), saved["model"]
    model = GemmaZeroModel(config)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=200, temperature=0.8, top_k=50, device="cpu"):
    """Returns the prompt plus its continuation; stops at the end-of-text token."""
    ids = torch.tensor([[EOS_TOKEN_ID] + tokenizer(prompt)["input_ids"]], device=device)  # stories start after EOS
    context = model.config.max_position_embeddings
    generated = []
    for _ in range(max_new_tokens):
        logits = model(ids[:, -context:])[:, -1, :].float() / temperature
        if top_k > 0:
            threshold = torch.topk(logits, top_k).values[:, [-1]]
            logits[logits < threshold] = -float("inf")
        next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        if next_token.item() == EOS_TOKEN_ID:
            break
        generated.append(next_token.item())
        ids = torch.cat([ids, next_token], dim=1)
    return prompt + tokenizer.decode(generated)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default="runs/model_weights.pth")
    parser.add_argument("--prompt", action="append", help="repeat for several prompts")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = load_model(args.weights, device)
    for prompt in args.prompt or DEFAULT_PROMPTS:
        story = generate(model, tokenizer, prompt, args.max_new_tokens, args.temperature, args.top_k, device)
        print(f"{'-' * 60}\n{story}\n")


if __name__ == "__main__":
    main()

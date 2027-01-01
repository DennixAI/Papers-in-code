# GemmaZero: a small Gemma 2/3-style language model trained on TinyStories

A 90.5M-parameter decoder-only transformer built from the architecture of Google's Gemma 2 and Gemma 3, trained from scratch on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (short children's stories written by GPT-3.5/4). It was trained on 454M tokens in 5.3 hours on two T4 GPUs.

On the full TinyStories validation set it reaches a **loss of 1.236 (perplexity 3.44)**, against 1.661 (perplexity 5.26) for the first version of this model, measured on exactly the same tokens.

Papers: [Gemma 2](https://arxiv.org/abs/2408.00118) (2024), [Gemma 3](https://arxiv.org/abs/2503.19786) (2025), [TinyStories](https://arxiv.org/abs/2305.07759) (2023).

## Results

| Model | Validation loss | Perplexity | Training tokens (real text) |
|---|---|---|---|
| First version (checkpoint-20000) | 1.661 | 5.26 | about 35M |
| **This version** | **1.236** | **3.44** | 454M |

Both models are scored by [compare_old_new.py](compare_old_new.py) on all 21,990 validation stories (4.72M tokens). Each story is scored on its own, and both models predict exactly the same tokens. Perplexity is e^loss; 3.44 means the model is, on average, about as uncertain as choosing among 3.4 equally likely next tokens.

The first version's README reported a loss of 1.83 and a perplexity of 4.00. Those came from two different measurements: the loss matches the notebook's evaluation of the step-10,000 checkpoint (1.82), and the perplexity came from a check on only 80 validation stories at the end of training. Perplexity 4.00 corresponds to a loss of 1.39, not 1.83.

![Training curves](training.png)

Validation during training was measured on the first 512 validation chunks (0.5M tokens); the last point is the full validation set (4.77M tokens), which is why the curve drops at the end. Validation loss fell at every check, and training and validation loss stay close, so the model is not overfitting: it saw almost every training story only once (0.96 passes over the data).

**Samples.** The same prompts, the same sampling settings (temperature 0.8, top-k 50), and the same random seed for both models:

> **First version:** The girl wanted to buy a balloon but she had to choose. She asked her mom to her, but her mom said no. She was very disappointed. [...] She learned that if she was happy, she could buy the expensive balloon a really high price. She was glad that she had allowed her to buy the expensive balloon and share it with someone else. The end.
>
> The girl was very happy, because she had found something so important. From

> **This version:** The girl wanted to buy a balloon but she had no money. She asked her mom for her money, but her mom said she couldn't buy it. The girl was very sad and started to cry.
>
> The girl's mom saw her crying and felt sorry for her. She said, "Let me show you how to buy a balloon." Then she gave the girl some money and showed her how to make a balloon. [...] She thanked her mom for showing her how to make a balloon and she was happy to share it with her friends.

The new model ends its stories by itself with an end-of-text token. The first version never saw that token during training, so it keeps writing until the length limit, often repeating "The end." All six samples are in [results/comparison.json](results/comparison.json).

## Architecture

| Setting | Value |
|---|---|
| Parameters | 90.5M (38.6M of them in the tied token embedding) |
| Layers | 6 |
| Hidden size | 768 |
| Feed-forward (GeGLU) width | 3,072 |
| Attention | 6 query heads, 2 key/value heads (grouped-query attention), head dimension 128 |
| Context | 1,024 tokens |
| Vocabulary | 50,257 (GPT-2 tokenizer) |

Gemma features in the model ([model.py](model.py), [modules.py](modules.py)):

- **RMSNorm with a unit offset:** the scale is (1 + w) with w starting at 0, so every norm starts as a plain normalization.
- **Sandwich normalization (Gemma 2/3):** RMSNorm before and after both the attention and the feed-forward block.
- **QK-norm (Gemma 3):** queries and keys are normalized per head before the dot product.
- **Local and global attention (Gemma 3):** five layers attend to the last 512 tokens only (sliding window); every sixth layer attends to the whole context.
- **Grouped-query attention:** three query heads share each key/value head.
- **GeGLU feed-forward** with tanh-approximated GELU.
- **Rotary position embeddings**, embeddings scaled by √768, tied input and output embeddings.
- **Final logit soft-capping (Gemma 2):** logits pass through 30·tanh(x/30).

Not included: Gemma 2's attention-logit soft-capping (Gemma 3 replaced it with QK-norm) and Gemma 3's separate RoPE base for global layers.

## Training

- **Data:** the 2.12M training stories are tokenized once, each followed by an end-of-text token, concatenated into one stream of 474M tokens, and cut into 1,024-token chunks ([data.py](data.py)). No compute is spent on padding.
- **Order:** chunks are shuffled with a fixed seed. The order depends only on the seed and the step, so a resumed run sees exactly the data it would have seen, on any number of GPUs.
- **Optimizer:** AdamW (β = 0.9, 0.95), weight decay 0.1 on weight matrices only, gradient clipping at 1.0.
- **Learning rate:** 300 warmup steps to 6e-4, then cosine decay to 6e-5.
- **Batch:** 64 sequences × 1,024 tokens = 65,536 tokens per step, split over two GPUs with DistributedDataParallel (8 sequences per GPU, 4 accumulation steps).
- **Length:** the script times the first 40 steps and fixes the run length to fit the time budget (`--max-hours`), capped at one pass over the data. Here: 6,930 steps, 454M tokens.
- **Precision:** fp16 mixed precision with loss scaling (the T4 has no native bfloat16).
- **Checkpoints:** every 500 steps, the full training state is uploaded to a private Hugging Face repository in one commit. Rerunning `train.py` resumes from the last checkpoint and refuses to resume if any setting has changed. A run stopped on two processes and resumed on one ended at the same loss as an uninterrupted run.

## Compute

One Kaggle session on two T4 GPUs: 45 minutes to download and tokenize TinyStories, **5.3 hours of training** at about 23,600 tokens per second, and 15 minutes for the final evaluation and comparison. About 6 hours in total.

## What changed from the first version

- **The Python files could not run.** `model.py`, `modules.py`, `train.py` and `inference.py` started with `%%writefile`, a notebook command that Python rejects.
- **RMSNorm added 1 in the wrong place.** The code computed (x·w) + 1 with w starting at 1, which shifts every normalized value by +1. Gemma computes x·(1 + w) with w starting at 0.
- **`config.py` crashed.** It used 4 key/value heads, which 6 query heads cannot be split across. The notebook used 2, which is kept here.
- **The learning-rate schedule in `train.py` never decayed.** The cosine schedule counted forward passes while being advanced once per optimizer step, so the learning rate was still 87% of its peak at the end.
- **About 80% of the compute went into padding.** Each story (about 220 tokens on average) was padded to 1,024 tokens. Training now uses packed chunks.
- **The model could not learn to stop.** The padding token was also the end-of-text token, and all of them were excluded from the loss. Each story now ends with an end-of-text token that the model learns to predict.
- **Resuming replayed the same stories**, because the data stream restarted from the beginning.
- **Missing Gemma parts:** the post-attention and post-feed-forward norms and the local/global attention pattern were added. GELU now uses Gemma's tanh approximation.
- **The README's results were inconsistent** (see Results above).
- **Token placeholders in code:** the empty `HF_TOKEN = ""` lines invited pasting a token into a public repository. The token is now read from the environment or a secret.

## Running it

```bash
pip install torch transformers datasets huggingface_hub numpy matplotlib
python train.py --max-hours 5.5                                        # one GPU
torchrun --standalone --nproc_per_node=2 train.py --max-hours 5.5      # two GPUs
python inference.py --weights runs/model_weights.pth --prompt "Once upon a time, a cat"
python compare_old_new.py runs/model_weights.pth                       # score against the first version
```

On Kaggle, [kaggle_train.ipynb](kaggle_train.ipynb) is the exact notebook that produced these results. It writes the files above, tokenizes the data, trains on both GPUs, and runs the comparison. Attach a private dataset holding your token and choose "GPU T4 x2".

The Hugging Face token is never written in code. `train.py` reads it from the `HF_TOKEN` environment variable, a Colab or Kaggle secret named `HF_TOKEN`, or a file named `hf_token` in an attached private Kaggle dataset, and it refuses to train without one. For a quick test without Hugging Face, pass `--local-store /tmp/store --model-preset tiny`.

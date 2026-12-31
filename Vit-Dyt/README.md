# DyT Vision Transformer on CIFAR-10

A 4.8M-parameter vision transformer that uses Dynamic Tanh (DyT) in place of every LayerNorm and a convolutional tokenizer in place of ViT's patch projection. Trained from scratch on CIFAR-10, it reaches **92.99% test accuracy** (93.10% validation), and 85.15% on the newer CIFAR-10.1 test set.

Everything is in [`dyt_cifar10.ipynb`](dyt_cifar10.ipynb): the model, augmentation, training loop, evaluation and Hugging Face checkpointing. [`modal_train.py`](modal_train.py) runs the same notebook unchanged on a Modal GPU.

![Training curves](plot.png)

## Research papers

- **Vision Transformer (ViT):** Dosovitskiy et al., *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"* (ICLR 2021).
- **Dynamic Tanh (DyT):** Zhu et al., *"Transformers without Normalization"* (CVPR 2025). DyT replaces normalization layers with `DyT(x) = gamma * tanh(alpha * x) + beta`.
- **Compact Convolutional Transformers (CCT):** Hassani et al., *"Escaping the Big Data Paradigm with Compact Transformers"* (2021). The source of the convolutional tokenizer used here.

## Results

| Dataset | Previous model (4x4 patches) | Current model (conv tokenizer) |
|---|---|---|
| Validation (5,000 held-out training images) | 87.56% | 93.10% |
| **CIFAR-10 test (official 10,000 images)** | 87.45% | **92.99%** |
| **CIFAR-10.1 v6 (2,000 newly collected images)** | 76.25% | **85.15%** |

The weights were chosen by best validation accuracy, at epoch 275 of 300. CIFAR-10 test accuracy matches validation within 0.1 points, so model selection did not overfit the validation split.

[CIFAR-10.1](https://github.com/modestyachts/CIFAR-10.1) (Recht et al., *"Do CIFAR-10 Classifiers Generalize to CIFAR-10?"*, 2018) is a newer test set of the same ten classes, collected years later with the original procedure. Its images are slightly harder, and published models typically score several points lower on it than on the CIFAR-10 test set.

The current model drops 7.8 points (93.0% to 85.2%), within that usual range. The previous model drops 11.2 points (87.4% to 76.2%). So the convolutional tokenizer also holds up better on new images, and its lead grows from 5.5 points on CIFAR-10 to 8.9 points on CIFAR-10.1. With 2,000 images, the CIFAR-10.1 accuracy is accurate to about ±1.6 points (95% interval).

![Accuracy on unseen images](benchmark.png)

Per-class accuracy. CIFAR-10.1 has 200 images per class, so its per-class figures carry about ±3 points of noise.

| Class | CIFAR-10 test, previous | CIFAR-10 test, current | CIFAR-10.1, previous | CIFAR-10.1, current |
|---|---|---|---|---|
| airplane | 90.1 | 94.3 | 68.0 | 77.0 |
| automobile | 94.7 | 97.1 | 71.0 | 77.5 |
| bird | 84.6 | 91.3 | 70.0 | 86.0 |
| cat | 75.8 | 83.7 | 67.0 | 78.0 |
| deer | 82.6 | 91.8 | 78.5 | 87.5 |
| dog | 80.2 | 89.5 | 71.0 | 80.0 |
| frog | 92.6 | 95.8 | 87.0 | 91.5 |
| horse | 90.8 | 94.6 | 80.5 | 91.0 |
| ship | 91.5 | 95.8 | 82.5 | 88.5 |
| truck | 91.6 | 96.0 | 87.0 | 94.5 |
| **overall** | **87.45** | **92.99** | **76.25** | **85.15** |

## Model

- **Tokenizer:** a 3x3 convolution (3 to 256 channels, no bias), ReLU, then a 3x3 max pool with stride 2. A 32x32 image becomes a 16x16 grid of 256 tokens, plus a learned position embedding.
- **Encoder:** 6 pre-norm transformer blocks, width 256, 4 attention heads, MLP width 1024. DyT comes before attention, before the MLP and before the classifier. There are no normalization layers anywhere. DropPath rises linearly to 0.1.
- **Head:** mean pooling over the tokens, then a linear classifier.

## Training recipe

- 45,000 training and 5,000 validation images, from a fixed split with seed 42. The test set is not used for any decision.
- 300 epochs, batch 256, AdamW with peak learning rate `3e-4`, 10 linear warmup epochs, then cosine decay to `1e-6`.
- Weight decay `0.05`, not applied to biases, DyT parameters, the position embedding or the CLS token.
- AMP and gradient clipping at 5.
- Random crop with 4-pixel padding, horizontal flip, and RandAugment `N=2, M=9` (on a 0–30 scale).
- On each batch, CutMix (`alpha=1.0`) or mixup (`alpha=0.2`), with equal probability.
- Label smoothing `0.1` on the training loss only. Clean-train and validation cross-entropy are unsmoothed.
- EMA weights with decay `0.999`, evaluated alongside the raw weights every epoch.
- Early stopping is allowed after epoch 200 if neither validation accuracy nor validation CE has improved for 40 epochs. This run used all 300 epochs.

## What was investigated

Clean training accuracy runs well above validation accuracy late in training, and the gap widens as the learning rate decays. These checks rule out a bug:

- The training and validation indices are disjoint.
- Clean-train and validation metrics are computed the same way: same deterministic preprocessing, eval mode, no augmentation, no mixing and no label smoothing.
- Validation loss is averaged over samples. An older plot summed it, which produced values around 50–190.
- Validation loss never rises. It falls until about epoch 275 and then levels off.

The gap is ordinary memorization of a 45k-image training set over 300 epochs. The experiments, all with the same split, seed and schedule:

| Experiment | Change | Best validation | Test | Gap at epoch 300 |
|---|---|---|---|---|
| `compact_cutmix_ls01_v2` | 4x4 patch embedding (64 tokens) | 87.56% | 87.45% | 6.5 points |
| `deit_aug_v1` | Previous model with DeiT-strength augmentation (RandAugment M=27, mixup 0.8, random erasing 0.25) | 82.14% | not run | 2.7 points |
| **`conv_stem_v1`** | **Convolutional tokenizer (256 tokens)** | **93.10%** | **92.99%** | **6.1 points** |

Stronger augmentation shrank the gap only by lowering both accuracies: the model underfit. The convolutional tokenizer left the gap about the same but raised validation accuracy by 5.5 points. It gives the transformer the locality prior it otherwise has to learn from data.

## Compute

On a T4 (Kaggle), one epoch takes about 2.7 minutes, so 300 epochs is about 13.7 GPU hours. On a Modal A10G the previous 64-token model ran at about 21 s/epoch. The 256-token model should take about 55 s/epoch, roughly 4.6 hours and $6.

## Running it

1. Store a Hugging Face write token as `HF_TOKEN`: an environment variable, a Colab secret, a Kaggle secret, or an `hf_token` file in an attached private Kaggle dataset. Never paste it into the notebook. Training refuses to start without it, because the uploaded checkpoints are the only protection against a lost session.
2. Set `HF_REPO_NAME` and `EXPERIMENT` in the configuration cell. Each experiment name gets its own folder, `checkpoints/generalization-v1/<EXPERIMENT>/validation` (or `final-50k`).
3. Run all cells on a GPU:
   - **Colab or Kaggle:** open the notebook and choose Run All.
   - **Modal:** run `modal deploy modal_train.py`, then `python modal_train.py <experiment>`. The setup steps are in the file's docstring.

Every five epochs the notebook uploads the full resume state (model, EMA, optimizer, scheduler, scaler, metric histories and RNG states), the best-accuracy and best-loss weights, `metrics.csv`, `loss_history.csv` and `training.png`.

When a session ends (Kaggle stops after 12 hours), run the same notebook again: it resumes from the last uploaded epoch. A checkpoint whose configuration, AMP setting or GPU count differs from the current run stops with an error and is never overwritten.

The finished `conv_stem_v1` run, with its best weights and metrics, is in `checkpoints/generalization-v1/conv_stem_v1/validation/`.

## Next steps

- Retrain on all 50,000 training images with `FINAL_TRAINING=True`, and report that run's test accuracy.
- Try stronger regularization now that the model has accuracy to spare. Candidates are DropPath 0.2 and moderate random erasing.
- Measure DyT against LayerNorm with this tokenizer, to isolate DyT's effect.

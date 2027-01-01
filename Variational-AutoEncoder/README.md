# Convolutional variational autoencoder on CelebA

A PyTorch VAE that encodes 128×128 face photos into 128 numbers and decodes them back. It is trained on CelebA with the official train/validation/test split. On the 19,962 test faces it reaches a loss of **440.8 per image**: a reconstruction error of 299.3 (mean squared error 0.0061 per pixel value, on a 0–1 scale) plus a KL divergence of 141.5.

Paper: Kingma & Welling, [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) (2013).

## Results

**Test reconstructions.** Rows 1 and 3 are test photos the model never trained on; rows 2 and 4 are the model's reconstructions from the 128-number code (the mean, without sampling noise).

![Test reconstructions](reconstructions_test.png)

**New faces.** Each face is decoded from 128 random numbers drawn from a standard normal distribution. None of them is a real person.

![Samples from the prior](samples.png)

**Interpolations.** Each row walks in a straight line through the code space from one test face to another. The faces change gradually, which shows the code space is smooth.

![Latent interpolations](interpolations.png)

**Training curves.** Training and validation loss stay close for all 50 epochs (443.2 and 446.4 at the end), so the model does not overfit. Validation loss was lowest at epoch 49, and those weights produced the test numbers.

![Loss curves](loss_curves.png)

| Split | Images | Loss per image | Reconstruction | KL | MSE per pixel value |
|---|---|---|---|---|---|
| Validation (best epoch 49) | 19,867 | 446.4 | 304.5 | 141.9 | 0.0062 |
| Test | 19,962 | 440.8 | 299.3 | 141.5 | 0.0061 |

The pictures are blurry. That is expected from a VAE trained with a pixel-wise squared-error loss: when the model is unsure about fine detail such as hair strands or backgrounds, the loss rewards predicting the average, which looks blurred.

## Model

| Part | Layers |
|---|---|
| Encoder | 5 × (3×3 convolution with stride 2, BatchNorm, LeakyReLU 0.2): 3 → 32 → 64 → 128 → 256 → 512 channels, 128 → 4 pixels |
| Latent | Linear layers from the 512×4×4 features to the mean and log-variance of 128 latent numbers |
| Decoder | Linear to 512×4×4, then 5 × (nearest-neighbour upsampling ×2, 3×3 convolution, BatchNorm, LeakyReLU) |
| Output | 3×3 convolution to RGB, then a sigmoid |

6.30M parameters. Sizes are derived from `image_size`, `channels` and `latent_dim` in [config.py](config.py), so changing them keeps the model consistent.

**Loss.** Summed squared pixel error plus the KL divergence between the encoder's distribution and a standard normal, averaged over the batch. The reparameterization trick (z = μ + σ·ε) makes sampling differentiable.

## Training

- **Data:** aligned CelebA photos (178×218), center-cropped to 148×148 and resized to 128×128. The official split gives 162,770 training, 19,867 validation and 19,962 test images. All images are decoded once into memory as 8-bit arrays (about 10 GB), so the GPU never waits for JPEG decoding.
- **Augmentation:** random horizontal flips.
- **Optimizer:** Adam, learning rate 1e-3 with one warmup epoch, then cosine decay to 1e-5, batch size 128, 50 epochs.
- **Precision:** mixed precision (fp16) on the GPU; the loss is computed in fp32, and the log-variance is clamped so exp() stays finite.
- **Reproducibility:** each epoch's shuffling, flips and sampling noise come from the seed and the epoch number, so a resumed run continues exactly where it stopped. This was tested by killing a run mid-training: the resumed run matched an uninterrupted run to the last digit.
- **Checkpoints:** after every epoch, the full training state, the best weights, the metrics and the current pictures are uploaded to a private Hugging Face repository in one commit. Rerunning `train.py` resumes from the last checkpoint, and refuses to resume if any setting in `config.py` has changed.

## Compute

One Kaggle session on a T4: about 40 minutes to decode CelebA into memory, then 50 epochs of about 139 seconds each, **about 2.3 hours in total**.

## What changed from the first version

The first version never produced usable results. These bugs were fixed:

- **Broken output layer.** The decoder ended with BatchNorm, LeakyReLU and **Dropout** before the sigmoid. During training, dropout zeroed 20% of the output values, which turned those pixels flat gray, and the LeakyReLU made dark pixels hard to produce. The decoder now ends with a plain convolution and the sigmoid.
- **Dropout throughout the encoder and decoder** was removed. It fights the reconstruction objective and is not part of a standard VAE.
- **Hard-coded sizes.** The flattened size 16,384 was hard-coded, so changing `hidden_dim` or `image_size` broke the model, and several constructor arguments were ignored. Sizes are now computed from the config.
- **18.5 GB of checkpoints with no resume.** A 77 MB checkpoint was saved every epoch and never deleted, yet training could not resume from it. Now there is one resumable checkpoint, stored on Hugging Face.
- **Impractical training budget.** Batch size 8 for 240 epochs was about 4.8 million steps. It is now batch size 128 for 50 epochs.
- **Unused settings and a misleading README.** Half of `config.py` (Hugging Face repository IDs, token variables, archive paths) was never read, and the README described streaming that the code did not do.
- **Image crop.** A 128×128 center crop without resizing cut off part of each face. The photos are now cropped to 148×148 and resized.
- **Unseeded initial weights** made runs unrepeatable.

## Running it

```bash
pip install -r requirements.txt
# CelebA with the official partition (needs a Kaggle account); on Kaggle, attach jessicali9530/celeba-dataset instead
kaggle datasets download jessicali9530/celeba-dataset -p data/celeba --unzip
python train.py
```

On Kaggle, [kaggle_train.ipynb](kaggle_train.ipynb) is the exact notebook that produced these results: it writes the files above and runs `train.py`. Attach the CelebA dataset and a private dataset holding your token, and pick a GPU.

The Hugging Face token is never written in code. `train.py` reads it from the `HF_TOKEN` environment variable, a Colab or Kaggle secret named `HF_TOKEN`, or a file named `hf_token` in an attached private Kaggle dataset, and it refuses to train without one. For a quick test without Hugging Face: `python train.py --local-store /tmp/vae-store --limit 500 --epochs 2`.

"""Settings for the CelebA VAE. A saved checkpoint resumes only if every value in CONFIG matches."""

CONFIG = dict(
    image_size=128,
    crop_size=148,                      # center crop of the 178x218 aligned faces, then resize to 128
    channels=(32, 64, 128, 256, 512),   # one stride-2 convolution per entry: 128 -> 4 pixels
    latent_dim=128,
    batch_size=128,
    epochs=50,
    learning_rate=1e-3,
    min_learning_rate=1e-5,
    warmup_epochs=1,
    kl_weight=1.0,                      # 1.0 is the standard VAE objective
    horizontal_flip=True,
    amp=True,
    seed=42,
)

HF_REPO = "vae-celeba-v2"           # created private under your Hugging Face account
EXPERIMENT = "celeba128_latent128_v1"  # checkpoint folder in that repository
OUT_DIR = "runs"

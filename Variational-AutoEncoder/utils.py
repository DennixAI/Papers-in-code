"""CelebA loading and plots.

Data: the aligned CelebA images with the official train/validation/test partition, as in the Kaggle
dataset jessicali9530/celeba-dataset (img_align_celeba/ and list_eval_partition.csv). On Kaggle,
attach that dataset; elsewhere, download it into data/celeba:
    kaggle datasets download jessicali9530/celeba-dataset -p data/celeba --unzip
"""
import csv
import glob
import os
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from torchvision.utils import make_grid  # noqa: E402

SPLITS = {"train": "0", "val": "1", "test": "2"}


def find_celeba(data_root=None):
    """Returns (image folder, partition csv)."""
    roots = [data_root] if data_root else ["/kaggle/input", "data/celeba"]
    for root in roots:
        for partition in sorted(glob.glob(os.path.join(root, "**", "list_eval_partition.csv"), recursive=True)):
            for images in sorted(glob.glob(os.path.join(os.path.dirname(partition), "**", "000001.jpg"),
                                           recursive=True)):
                return Path(images).parent, Path(partition)
    raise FileNotFoundError("CelebA not found; see the instructions at the top of utils.py")


def _load_image(args):
    from PIL import Image

    path, crop_size, image_size = args
    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        left, top = (width - crop_size) // 2, (height - crop_size) // 2
        image = image.crop((left, top, left + crop_size, top + crop_size))
        image = image.resize((image_size, image_size), Image.BICUBIC, reducing_gap=None)
        return np.asarray(image, dtype=np.uint8)


def load_celeba(cfg, data_root=None, limit=None, workers=None):
    """Decodes every image once into memory as uint8 (about 10 GB for 128x128).
    Returns {split: uint8 tensor of shape (N, H, W, 3)}."""
    image_dir, partition_csv = find_celeba(data_root)
    with open(partition_csv) as stream:
        rows = list(csv.DictReader(stream))
    key = "image_id" if "image_id" in rows[0] else list(rows[0])[0]
    value = "partition" if "partition" in rows[0] else list(rows[0])[1]
    data = {}
    for split, code in SPLITS.items():
        names = [row[key] for row in rows if row[value].strip() == code]
        if limit:
            names = names[:limit]
        jobs = [(image_dir / name, cfg["crop_size"], cfg["image_size"]) for name in names]
        array = np.empty((len(jobs), cfg["image_size"], cfg["image_size"], 3), dtype=np.uint8)
        with Pool(workers or os.cpu_count()) as pool:
            for i, image in enumerate(pool.imap(_load_image, jobs, chunksize=256)):
                array[i] = image
        data[split] = torch.from_numpy(array)
        print(f"{split}: {len(array):,} images from {image_dir}", flush=True)
    return data


def to_float(batch_uint8, device):
    """(N, H, W, 3) uint8 on CPU -> (N, 3, H, W) float in [0, 1] on device."""
    return batch_uint8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)


def save_grid(images, path, nrow):
    grid = make_grid(images.float().clamp(0, 1).cpu(), nrow=nrow, padding=2, pad_value=1.0)
    plt.imsave(path, grid.permute(1, 2, 0).numpy())


def plot_history(history, path):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, title in zip(axes, ("loss", "recon", "kl"),
                              ("Total loss per image", "Reconstruction (summed squared error)", "KL divergence")):
        ax.plot(epochs, [row[f"train_{key}"] for row in history], label="train")
        ax.plot(epochs, [row[f"val_{key}"] for row in history], label="validation")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

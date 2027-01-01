"""Train the convolutional VAE on CelebA at 128x128.

python train.py                 # checkpoints to Hugging Face; rerun the same command to resume

Each epoch is fully determined by the seed and the epoch number, so a resumed run continues exactly
where it stopped. Resuming is refused if any value in config.CONFIG has changed.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from config import CONFIG, EXPERIMENT, HF_REPO, OUT_DIR
from hf_checkpoint import HFCheckpointStore, LocalCheckpointStore
from model import VariationalAutoencoder, vae_loss
from utils import load_celeba, plot_history, save_grid, to_float

CHECKPOINT_NAME = "latest_full_checkpoint.pth"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=None, help="folder holding CelebA (default: search Kaggle and data/celeba)")
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--local-store", default=None, help="smoke tests only: keep checkpoints in this folder")
    p.add_argument("--limit", type=int, default=None, help="smoke tests only: images per split")
    p.add_argument("--epochs", type=int, default=None, help="smoke tests only: override CONFIG epochs")
    p.add_argument("--workers", type=int, default=None)
    return p.parse_args()


def learning_rate(epoch_progress, cfg):
    if epoch_progress < cfg["warmup_epochs"]:
        return cfg["learning_rate"] * max(epoch_progress / cfg["warmup_epochs"], 0.01)
    span = max(cfg["epochs"] - cfg["warmup_epochs"], 1e-9)
    t = min(1.0, (epoch_progress - cfg["warmup_epochs"]) / span)
    return cfg["min_learning_rate"] + 0.5 * (cfg["learning_rate"] - cfg["min_learning_rate"]) * (1 + math.cos(math.pi * t))


@torch.no_grad()
def evaluate(model, images, cfg, device, seed):
    """Mean per-image loss terms. Sampling noise comes from a fixed seed so epochs compare fairly."""
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    totals = torch.zeros(3, dtype=torch.float64)
    for start in range(0, len(images), 500):
        x = to_float(images[start:start + 500], device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=cfg["amp"] and device.type == "cuda"):
            reconstructed, mu, log_var = model(x, generator)
        loss, recon, kl = vae_loss(reconstructed, x, mu, log_var, cfg["kl_weight"])
        totals += torch.tensor([loss.item(), recon.item(), kl.item()], dtype=torch.float64) * len(x)
    model.train()
    loss, recon, kl = (totals / len(images)).tolist()
    pixels = 3 * cfg["image_size"] ** 2
    return dict(loss=loss, recon=recon, kl=kl, mse_per_pixel=recon / pixels)


def main():
    args = parse_args()
    cfg = dict(CONFIG)
    if args.epochs:
        cfg["epochs"] = args.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    amp = cfg["amp"] and device.type == "cuda"
    run_config = dict(cfg, channels=list(cfg["channels"]), data="CelebA aligned, official partition",
                      limit=args.limit)

    store = (LocalCheckpointStore(args.local_store, EXPERIMENT) if args.local_store
             else HFCheckpointStore(HF_REPO, EXPERIMENT))
    print(f"Checkpoints: {store.describe()} | device {device}", flush=True)

    data = load_celeba(cfg, args.data_root, args.limit, args.workers)
    train_images = data["train"]
    steps_per_epoch = len(train_images) // cfg["batch_size"]

    torch.manual_seed(cfg["seed"])  # initial weights
    model = VariationalAutoencoder(cfg["image_size"], tuple(cfg["channels"]), cfg["latent_dim"]).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start_epoch, history, best = 0, [], dict(val_loss=float("inf"), epoch=None, weights=None)
    path = store.download(CHECKPOINT_NAME, out_dir / "resume")
    if path is not None:
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state.get("config") != run_config:
            raise RuntimeError("The saved checkpoint was made with different settings. Restore them to resume, "
                               "or change EXPERIMENT in config.py to start a separate run.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, history, best = state["epoch"], state["history"], state["best"]
        print(f"Resumed after epoch {start_epoch}.", flush=True)
    else:
        print("No checkpoint found; starting a new run.", flush=True)

    for epoch in range(start_epoch, cfg["epochs"]):
        epoch_start = time.time()
        torch.manual_seed(cfg["seed"] + epoch)  # reparameterization noise for this epoch
        order = torch.randperm(len(train_images), generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
        flips = torch.rand(len(train_images), generator=torch.Generator().manual_seed(10_000 + cfg["seed"] + epoch)) < 0.5
        model.train()
        sums = torch.zeros(3, dtype=torch.float64, device=device)
        for step in range(steps_per_epoch):
            lr = learning_rate(epoch + step / steps_per_epoch, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr
            idx = order[step * cfg["batch_size"]:(step + 1) * cfg["batch_size"]]
            x = to_float(train_images[idx], device)
            if cfg["horizontal_flip"]:
                flip = flips[idx].to(device)
                x = torch.where(flip[:, None, None, None], x.flip(3), x)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                reconstructed, mu, log_var = model(x)
            loss, recon, kl = vae_loss(reconstructed, x, mu, log_var, cfg["kl_weight"])
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            sums += torch.stack([loss.detach(), recon.detach(), kl.detach()]).double()
        train = (sums / steps_per_epoch).tolist()
        if not all(math.isfinite(v) for v in train):
            raise RuntimeError(f"non-finite training loss in epoch {epoch + 1}; checkpoint not updated")
        val = evaluate(model, data["val"], cfg, device, seed=cfg["seed"])
        row = dict(epoch=epoch + 1, train_loss=train[0], train_recon=train[1], train_kl=train[2],
                   val_loss=val["loss"], val_recon=val["recon"], val_kl=val["kl"],
                   val_mse_per_pixel=val["mse_per_pixel"], lr=lr, seconds=time.time() - epoch_start)
        history.append(row)
        if val["loss"] < best["val_loss"]:
            best = dict(val_loss=val["loss"], epoch=epoch + 1,
                        weights={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        print(f"epoch {epoch + 1}/{cfg['epochs']} | train {train[0]:.1f} (recon {train[1]:.1f}, kl {train[2]:.1f}) | "
              f"val {val['loss']:.1f} (recon {val['recon']:.1f}, kl {val['kl']:.1f}, "
              f"MSE/pixel {val['mse_per_pixel']:.5f}) | {row['seconds']:.0f}s", flush=True)

        # Checkpoint after every epoch: full resume state, best weights, metrics and current pictures.
        model.eval()
        with torch.no_grad():
            val_x = to_float(data["val"][:8], device)
            save_grid(torch.cat([val_x, model.decoder(model.encoder(val_x)[0])]), out_dir / "reconstructions_val.png", nrow=8)
        model.train()
        plot_history(history, out_dir / "loss_curves.png")
        state = dict(config=run_config, epoch=epoch + 1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scaler=scaler.state_dict(), history=history, best=best)
        torch.save(state, out_dir / CHECKPOINT_NAME)
        torch.save(dict(model=best["weights"], config=run_config, epoch=best["epoch"], val_loss=best["val_loss"]),
                   out_dir / "best_weights.pth")
        with open(out_dir / "metrics.csv", "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        store.upload({CHECKPOINT_NAME: out_dir / CHECKPOINT_NAME, "best_weights.pth": out_dir / "best_weights.pth",
                      "metrics.csv": out_dir / "metrics.csv", "loss_curves.png": out_dir / "loss_curves.png",
                      "reconstructions_val.png": out_dir / "reconstructions_val.png"},
                     f"{EXPERIMENT}: epoch {epoch + 1}/{cfg['epochs']}")

    # Final report on the untouched test split, with the weights that scored best on validation.
    model.load_state_dict(best["weights"])
    model.eval()
    test = evaluate(model, data["test"], cfg, device, seed=cfg["seed"])
    results = dict(best_epoch=best["epoch"], best_val_loss=best["val_loss"], test=test,
                   train_images=len(train_images), val_images=len(data["val"]), test_images=len(data["test"]))
    (out_dir / "final_metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)

    generator = torch.Generator(device=device).manual_seed(0)
    test_x = to_float(data["test"][:16], device)
    with torch.no_grad():
        mu, _ = model.encoder(test_x)
        save_grid(torch.cat([test_x[:8], model.decoder(mu[:8]), test_x[8:16], model.decoder(mu[8:16])]),
                  out_dir / "reconstructions_test.png", nrow=8)
        save_grid(model.sample(64, device, generator), out_dir / "samples.png", nrow=8)
        steps = torch.linspace(0, 1, 10, device=device)[:, None]
        rows = [model.decoder(mu[a] * (1 - steps) + mu[b] * steps) for a, b in ((0, 1), (2, 3), (4, 5), (6, 7))]
        save_grid(torch.cat(rows), out_dir / "interpolations.png", nrow=10)
    store.upload({name: out_dir / name for name in ("final_metrics.json", "reconstructions_test.png",
                                                     "samples.png", "interpolations.png")},
                 f"{EXPERIMENT}: test metrics and pictures")


if __name__ == "__main__":
    main()

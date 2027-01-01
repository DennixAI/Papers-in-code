"""Train GemmaZero on TinyStories.

Single GPU:  python train.py
Two GPUs:    torchrun --standalone --nproc_per_node=2 train.py

The run length is fixed once, from the speed measured over the first steps and --max-hours, and is
stored in the checkpoint. Checkpoints go to Hugging Face; rerunning the same command resumes from the
last one, on any number of GPUs, and refuses to resume if a setting has changed.
"""
import argparse
import contextlib
import csv
import json
import math
import os
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from config import GemmaZeroConfig
from data import PackedTokens, ShuffledOrder, prepare_tinystories
from hf_checkpoint import HFCheckpointStore, LocalCheckpointStore
from model import GemmaZeroModel

CHECKPOINT_NAME = "latest_full_checkpoint.pth"
WEIGHTS_NAME = "model_weights.pth"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--hf-repo", default="gemma-zero-v2", help="'name' (under your account) or 'owner/name'")
    p.add_argument("--experiment", default="tinystories_packed_v1", help="checkpoint folder in the repo")
    p.add_argument("--local-store", default=None, help="smoke tests only: keep checkpoints in this folder")
    p.add_argument("--max-hours", type=float, default=6.0, help="training time budget for the whole run")
    p.add_argument("--max-epochs", type=float, default=1.0, help="upper limit in passes over the data")
    p.add_argument("--session-hours", type=float, default=11.0, help="checkpoint and exit after this long")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--micro-batch", type=int, default=8, help="sequences per GPU per forward pass")
    p.add_argument("--global-batch", type=int, default=64, help="sequences per optimizer step")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--benchmark-steps", type=int, default=40, help="steps timed to fix the run length")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-chunks", type=int, default=512, help="validation chunks for periodic checks")
    p.add_argument("--ckpt-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--amp", choices=["auto", "fp16", "bf16", "off"], default="auto")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--model-preset", choices=["full", "tiny"], default="full", help="tiny: smoke tests")
    p.add_argument("--num-proc", type=int, default=1, help="processes for tokenization")
    return p.parse_args()


def model_config(preset):
    if preset == "tiny":
        return GemmaZeroConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                               sliding_window=16, sliding_window_pattern=2)
    return GemmaZeroConfig()


def setup_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"  # gloo: CPU smoke tests
        if backend == "nccl":
            torch.cuda.set_device(local_rank)
        # Uploads on rank 0 can take minutes; the other ranks wait at a barrier meanwhile.
        dist.init_process_group(backend, timeout=timedelta(minutes=60))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    return world_size, rank, device


def resolve_amp(choice, device):
    if device.type != "cuda" or choice == "off":
        return "off"
    if choice == "auto":
        major, _ = torch.cuda.get_device_capability(device)
        return "bf16" if major >= 8 else "fp16"  # T4 (7.5) has no native bfloat16
    return choice


def lr_at(step, args, total_steps):
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    if total_steps is None:
        raise RuntimeError("run length must be fixed before warmup ends")
    progress = min(1.0, (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


def broadcast_int(value, device, world_size):
    if world_size == 1:
        return value
    tensor = torch.tensor([value], dtype=torch.long, device=device)
    dist.broadcast(tensor, src=0)
    return int(tensor.item())


def all_reduce_sum(values, device, world_size):
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    if world_size > 1:
        dist.all_reduce(tensor)
    return tensor.tolist()


def barrier(world_size):
    if world_size > 1:
        dist.barrier()


@torch.no_grad()
def evaluate(model, data, num_chunks, micro_batch, rank, world_size, device, amp_dtype):
    model.eval()
    chunk_ids = list(range(min(num_chunks, data.num_chunks)))[rank::world_size]
    loss_sum, token_count = 0.0, 0
    for start in range(0, len(chunk_ids), micro_batch):
        x, y = data.batch(chunk_ids[start:start + micro_batch])
        x, y = x.to(device), y.to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(x)
        loss_sum += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1),
                                    reduction="sum").item()
        token_count += y.numel()
    model.train()
    loss_sum, token_count = all_reduce_sum([loss_sum, token_count], device, world_size)
    return loss_sum / token_count


def write_csv(path, header, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    args = parse_args()
    world_size, rank, device = setup_distributed()
    is_main = rank == 0
    log = (lambda *a: print(*a, flush=True)) if is_main else (lambda *a: None)
    session_start = time.time()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    per_step_per_rank = args.global_batch // world_size
    if args.global_batch % (world_size * args.micro_batch):
        raise ValueError("global batch must be a multiple of micro batch x number of GPUs")
    accum_steps = per_step_per_rank // args.micro_batch
    if not 10 < args.benchmark_steps < args.warmup_steps:
        raise ValueError("benchmark steps must be above 10 and finish inside warmup")

    amp = resolve_amp(args.amp, device)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(amp)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Settings that change the result. A checkpoint resumes only if they all match.
    config = model_config(args.model_preset)
    run_config = dict(model=asdict(config), seq_len=args.seq_len, global_batch=args.global_batch,
                      lr=args.lr, min_lr=args.min_lr, warmup_steps=args.warmup_steps,
                      weight_decay=args.weight_decay, grad_clip=args.grad_clip, seed=args.seed,
                      amp=amp, max_epochs=args.max_epochs, data="roneneldan/TinyStories packed, GPT-2 tokens")

    store = None
    if is_main:
        store = (LocalCheckpointStore(args.local_store, args.experiment) if args.local_store
                 else HFCheckpointStore(args.hf_repo, args.experiment))
        log(f"Checkpoints: {store.describe()}")
        if not (Path(args.data_dir) / "val.bin.json").exists():
            prepare_tinystories(args.data_dir, num_proc=args.num_proc if args.num_proc > 1 else None)
    barrier(world_size)
    train_data = PackedTokens(Path(args.data_dir) / "train.bin", args.seq_len)
    val_data = PackedTokens(Path(args.data_dir) / "val.bin", args.seq_len)
    order = ShuffledOrder(train_data.num_chunks, args.seed)
    max_steps_by_data = int(args.max_epochs * train_data.num_chunks) // args.global_batch
    tokens_per_step = args.global_batch * args.seq_len
    log(f"Train chunks: {train_data.num_chunks:,} ({train_data.num_chunks * args.seq_len / 1e6:.0f}M tokens) | "
        f"val chunks: {val_data.num_chunks:,} | {world_size} GPU(s), micro batch {args.micro_batch}, "
        f"accumulation {accum_steps}, {tokens_per_step:,} tokens/step | precision {amp}")

    model = GemmaZeroModel(config).to(device)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    log(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]  # norm scales
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}],
                                  lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", enabled=amp == "fp16")

    step, total_steps, train_seconds = 0, None, 0.0
    history = dict(train=[], val=[])  # train: (step, loss, lr, tokens/s); val: (step, loss)
    resume_dir = out_dir / "resume"
    if is_main:
        path = store.download(CHECKPOINT_NAME, resume_dir)
        flag = 1 if path is not None else 0
    else:
        flag = 0
    if broadcast_int(flag, device, world_size):
        state = torch.load(resume_dir / CHECKPOINT_NAME, map_location="cpu", weights_only=False)
        if state.get("config") != run_config:
            raise RuntimeError("The saved checkpoint was made with different settings. Restore them to resume, "
                               "or pass a new --experiment name to start a separate run.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step, total_steps = state["step"], state["total_steps"]
        train_seconds, history = state["train_seconds"], state["history"]
        log(f"Resumed after step {step} of {total_steps}.")
        del state
    else:
        log("No checkpoint found; starting a new run.")
    barrier(world_size)

    train_model = model
    if world_size > 1:
        train_model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)

    def save_checkpoint(final=False):
        if is_main:
            weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            state = dict(config=run_config, step=step, total_steps=total_steps, model=weights,
                         optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                         train_seconds=train_seconds, history=history)
            tmp = out_dir / "upload"
            tmp.mkdir(exist_ok=True)
            torch.save(state, tmp / CHECKPOINT_NAME)
            torch.save(dict(model=weights, model_config=asdict(config), step=step), out_dir / WEIGHTS_NAME)
            write_csv(tmp / "train_log.csv", ["step", "train_loss", "lr", "tokens_per_sec"], history["train"])
            write_csv(tmp / "val_log.csv", ["step", "val_loss"], history["val"])
            files = {CHECKPOINT_NAME: tmp / CHECKPOINT_NAME, WEIGHTS_NAME: out_dir / WEIGHTS_NAME,
                     "train_log.csv": tmp / "train_log.csv", "val_log.csv": tmp / "val_log.csv"}
            if final and (out_dir / "final_metrics.json").exists():
                files["final_metrics.json"] = out_dir / "final_metrics.json"
            store.upload(files, f"{args.experiment}: step {step}/{total_steps}" + (" (final)" if final else ""))
            del state
        barrier(world_size)

    if total_steps is not None and step >= total_steps:
        log("This run is already complete.")
    model.train()
    window_loss, window_tokens, window_start = 0.0, 0, time.time()
    timer_start, timer_step = None, step + 10  # skip the first steps, which include warm-up costs
    while total_steps is None or step < total_steps:
        step_start = time.time()
        lr = lr_at(step, args, total_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        step_loss = torch.zeros((), device=device)
        for micro in range(accum_steps):
            first = step * args.global_batch + rank * per_step_per_rank + micro * args.micro_batch
            x, y = train_data.batch([order[n] for n in range(first, first + args.micro_batch)])
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            sync = micro == accum_steps - 1
            context = train_model.no_sync() if (world_size > 1 and not sync) else contextlib.nullcontext()
            with context:
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    logits = train_model(x)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1))
                scaler.scale(loss / accum_steps).backward()
            step_loss += loss.detach() / accum_steps
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        step += 1
        step_seconds = time.time() - step_start
        train_seconds += step_seconds
        if world_size > 1:
            dist.all_reduce(step_loss, op=dist.ReduceOp.AVG)
        loss_value = step_loss.item()
        if not math.isfinite(loss_value):
            raise RuntimeError(f"non-finite training loss at step {step}; checkpoint not updated")
        window_loss += loss_value
        window_tokens += tokens_per_step

        # Fix the run length once, from measured speed.
        if total_steps is None:
            if step == timer_step:
                timer_start = time.time()
            if step == timer_step + args.benchmark_steps - 10:
                seconds_per_step = (time.time() - timer_start) / (args.benchmark_steps - 10)
                # Reserve 10% of the budget for validation and checkpoint uploads.
                by_time = int(args.max_hours * 3600 * 0.9 / seconds_per_step)
                chosen = max(args.warmup_steps + 1, min(max_steps_by_data, by_time))
                total_steps = broadcast_int(chosen, device, world_size)
                log(f"Measured {seconds_per_step:.2f} s/step ({tokens_per_step / seconds_per_step:,.0f} tokens/s). "
                    f"Run length fixed at {total_steps:,} steps = {total_steps * tokens_per_step / 1e6:.0f}M tokens "
                    f"({total_steps * args.global_batch / train_data.num_chunks:.2f} passes over the data), "
                    f"about {total_steps * seconds_per_step / 3600:.1f} h of training.")

        if step % args.log_every == 0:
            elapsed = time.time() - window_start
            tokens_per_sec = window_tokens / elapsed
            history["train"].append((step, window_loss / args.log_every, lr, round(tokens_per_sec)))
            remaining = "" if total_steps is None else (
                f" | ETA {(total_steps - step) * elapsed / args.log_every / 3600:.2f} h")
            log(f"step {step}/{total_steps or '?'} | loss {window_loss / args.log_every:.4f} | lr {lr:.2e} | "
                f"{tokens_per_sec:,.0f} tok/s{remaining}")
            window_loss, window_tokens, window_start = 0.0, 0, time.time()

        done = total_steps is not None and step >= total_steps
        if step % args.eval_every == 0 and not done:
            val_loss = evaluate(model, val_data, args.eval_chunks, args.micro_batch, rank, world_size, device, amp_dtype)
            history["val"].append((step, val_loss))
            log(f"step {step} | validation loss {val_loss:.4f} (perplexity {math.exp(val_loss):.2f})")
            window_start = time.time()
        # Rank 0 decides for every GPU, so all of them stop at the same step.
        out_of_session = bool(broadcast_int(int(time.time() - session_start > args.session_hours * 3600),
                                            device, world_size))
        if (step % args.ckpt_every == 0 and not done) or (out_of_session and not done):
            save_checkpoint()
            window_start = time.time()
        if out_of_session and not done:
            log("Session time limit reached; checkpoint saved. Run the same command again to resume.")
            break

    if total_steps is not None and step >= total_steps:
        log("Training complete; scoring the full validation set.")
        val_loss = evaluate(model, val_data, val_data.num_chunks, args.micro_batch, rank, world_size, device, amp_dtype)
        if not history["val"] or history["val"][-1][0] != step:
            history["val"].append((step, val_loss))
        if is_main:
            metrics = dict(step=step, total_steps=total_steps, tokens_seen=step * tokens_per_step,
                           train_hours=train_seconds / 3600, val_loss=val_loss, val_perplexity=math.exp(val_loss),
                           val_tokens=val_data.num_chunks * args.seq_len)
            (out_dir / "final_metrics.json").write_text(json.dumps(metrics, indent=2))
            log(json.dumps(metrics, indent=2))
        save_checkpoint(final=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

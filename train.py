"""Train a BabyLM hybrid decoder on the packed targets produced by prep.py."""
import argparse
import hashlib
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from backends import BACKENDS, build_model, checkpoint_backend, checkpoint_config, logits_for


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def precision(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


class Packs:
    def __init__(self, root, split, manifest):
        meta = manifest[split]
        width = manifest["seq_len"]
        raw = np.memmap(root / f"{split}.bin", dtype="<u2", mode="r")
        if raw.size != meta["packs"] * width or raw.size != meta["tokens"] + meta["padding"]:
            raise ValueError(f"{split}.bin does not match manifest.json")
        self.rows = raw.reshape(-1, width)
        self.padding = meta["padding"]

    def __len__(self):
        return len(self.rows)

    def tokens_in(self, indices):
        return len(indices) * self.rows.shape[1] - self.padding * int(len(self) - 1 in indices)

    def batch(self, indices, device):
        targets = torch.from_numpy(self.rows[indices].astype(np.int64)).to(device)
        inputs = F.pad(targets[:, :-1], (1, 0), value=1)  # BOS predicts the first packed target.
        return inputs, targets


def summed_nll(model, packs, indices, device):
    inputs, targets = packs.batch(indices, device)
    with precision(device):
        logits = logits_for(model, inputs)
        return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(),
                               ignore_index=0, reduction="sum")


@torch.inference_mode()
def dev_nll(model, dev, batch_size, device):
    model.eval()
    indices = np.arange(len(dev))
    total = torch.zeros((), dtype=torch.float64, device=device)
    for start in range(0, len(dev), batch_size):
        total += summed_nll(model, dev, indices[start:start + batch_size], device)
    model.train()
    return total.item() / dev.tokens_in(indices)


def save_checkpoint(path, checkpoint):
    tmp = path.with_suffix(".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(path)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=BACKENDS, help="model backend (default custom, inherited on resume)")
    p.add_argument("--n-streams", type=int, help="residual streams (default 4)")
    p.add_argument("--seed", type=int, help="initialization and shuffle seed (default 17)")
    p.add_argument("--epochs", type=int, help="total epochs (default 6, inherited on resume)")
    p.add_argument("--batch-size", type=int, help="packs per microbatch (default 8)")
    p.add_argument("--grad-accum", type=int, help="microbatches per optimizer update (default 4)")
    p.add_argument("--lr", type=float, help="constant AdamW learning rate (default 3e-4)")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--bench", action="store_true", help="time training updates and exit (default 10)")
    p.add_argument("--max-steps", type=int, help="stop at this absolute optimizer step")
    p.add_argument("--compile", action="store_true", help="use torch.compile")
    p.add_argument("--resume", type=Path, metavar="CHECKPOINT")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return p.parse_args()


def main():
    args = parse_args()
    ckpt = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    epochs = args.epochs if args.epochs is not None else (ckpt["epochs"] if ckpt else 6)
    defaults = dict(n_streams=4, seed=17, batch_size=8, grad_accum=4, lr=3e-4)
    settings = ckpt["settings"] if ckpt else defaults.copy()
    for key in defaults:
        value = getattr(args, key)
        if value is not None:
            if ckpt and value != settings[key]:
                raise ValueError(f"--{key.replace('_', '-')} differs from checkpoint")
            settings[key] = value
    batch_size, accum = settings["batch_size"], settings["grad_accum"]
    if min(epochs, batch_size, accum, settings["n_streams"]) < 1 or not (0 < settings["lr"] < math.inf):
        raise ValueError("Epochs, batch sizes, stream count, and learning rate must be positive")
    if settings["seed"] < 0:
        raise ValueError("--seed must be nonnegative")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("--max-steps must be positive")
    if args.bench and args.resume:
        raise ValueError("Benchmarking starts a fresh model")
    limit = args.max_steps or (10 if args.bench else math.inf)

    manifest_bytes = (args.data_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    fingerprint = hashlib.sha256(manifest_bytes).hexdigest()
    if ckpt and fingerprint != ckpt["manifest_sha256"]:
        raise ValueError("Training data manifest differs from checkpoint")
    train = Packs(args.data_dir, "train", manifest)
    dev = Packs(args.data_dir, "dev", manifest)
    device = select_device(args.device)
    torch.random.default_generator.manual_seed(settings["seed"])
    backend = checkpoint_backend(args.backend, ckpt)
    model = build_model(backend, config=ckpt["config"] if ckpt else None,
                        n_streams=settings["n_streams"], vocab_size=manifest["vocab_size"],
                        seq_len=manifest["seq_len"], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
    epoch = cursor = step = 0
    best = math.inf
    history = []
    if ckpt:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        epoch, cursor, step = ckpt["epoch"], ckpt["cursor"], ckpt["step"]
        best, history = ckpt["best_nll"], ckpt["history"]
        del ckpt
    runner = torch.compile(model) if args.compile else model
    run_prefix = "" if backend == "custom" else f"{backend}-"
    out = args.out_dir or (args.resume.parent if args.resume else
                           Path("runs") / f"{run_prefix}s{settings['n_streams']}-seed{settings['seed']}")
    if not args.bench:
        out.mkdir(exist_ok=True, parents=True)
        if args.resume:
            if args.resume.resolve() != (out / "last.pt").resolve():
                raise ValueError("Resume from the run's last.pt in its original output directory")
        elif any((out / name).exists() for name in ("best.pt", "last.pt", "metrics.jsonl")):
            raise FileExistsError(f"Run already exists in {out}. Resume it or specify a fresh --out-dir")

    start_time = time.perf_counter()
    measured_tokens = 0
    while epoch < epochs and step < limit:
        # Regenerate the same permutation on resume without saving a sampler or RNG state.
        order = np.random.default_rng(settings["seed"] + epoch).permutation(len(train))
        halfway = (len(train) + 1) // 2
        while cursor < len(train) and step < limit:
            boundary = halfway if cursor < halfway else len(train)
            end = min(cursor + batch_size * accum, boundary)
            group = order[cursor:end]
            tokens = train.tokens_in(group)
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(group), batch_size):
                loss = summed_nll(runner, train, group[start:start + batch_size], device)
                (loss / tokens).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            cursor = end
            step += 1
            measured_tokens += tokens
            if args.bench or (cursor != boundary and step != limit):
                continue
            nll = dev_nll(runner, dev, batch_size, device)
            if not math.isfinite(nll):
                raise FloatingPointError(f"Nonfinite dev NLL at step {step}")
            row = dict(step=step, epoch=epoch + cursor / len(train), dev_nll=nll)
            history.append(row)
            improved = nll < best
            best = min(best, nll)
            done = cursor == len(train)
            checkpoint = dict(backend=backend, config=checkpoint_config(model), model=model.state_dict(),
                              optimizer=optimizer.state_dict(),
                              settings=settings, epochs=epochs, manifest_sha256=fingerprint,
                              tokenizer_sha256=manifest["tokenizer_sha256"], step=step,
                              epoch=epoch + int(done), cursor=0 if done else cursor,
                              best_nll=best, history=history)
            if improved:
                save_checkpoint(out / "best.pt", checkpoint)
            save_checkpoint(out / "last.pt", checkpoint)
            metrics = out / "metrics.jsonl"
            tmp = metrics.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in history))
            tmp.replace(metrics)
            print(json.dumps(row), flush=True)
        epoch += 1
        cursor = 0
    if args.bench:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start_time
        print(json.dumps(dict(steps=step, tokens=measured_tokens, seconds=seconds,
                              tokens_per_second=measured_tokens / seconds)))


if __name__ == "__main__":
    main()

"""Direct, temperature-one causal scoring on the pinned BabyLM strict evaluation data."""
import argparse
import hashlib
import json
from collections import defaultdict
from itertools import batched, islice
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import torch
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer
from torch.nn import functional as F
from tqdm import tqdm

from backends import BACKENDS, build_model, checkpoint_backend, context_length, logits_for
from train import precision, select_device

REPO = "BabyLM-community/BabyLM-2026-Strict-Evals"
REVISION = "8d52da9424a9ff30b9e8266c4f751aba9c504233"
EWOK = "evaluation_data/fast_eval/ewok_fast.zip"


def candidates(task, row, subset):
    """Return the subgroup and (prefix, completion) pairs, correct candidate first."""
    if task == "blimp":
        return subset, [("", row[key]) for key in ("sentence_good", "sentence_bad")]
    if task == "entity_tracking":
        if any("nothing" in option for option in row["options"]):
            return subset, []
        return f"{subset}_{row['numops']}_ops", [(row["input_prefix"], o) for o in row["options"]]
    return subset, [(row[key], " " + row["Target1"]) for key in ("Context1", "Context2")]


@torch.inference_mode()
def log_likelihoods(model, tokenizer, pairs, device):
    texts = [prefix + completion for prefix, completion in pairs]
    encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
    width = max(len(e.ids) for e in encodings)
    if width > context_length(model):
        raise ValueError(f"Evaluation example exceeds model context ({width} tokens)")
    inputs, targets = [], []
    for (prefix, _), enc in zip(pairs, encodings, strict=True):
        ids = enc.ids
        padding = [0] * (width - len(ids))
        inputs.append([1] + ids[:-1] + padding)
        # A BPE token can straddle the boundary after a trailing prefix space.
        scored = [i if end > len(prefix) else 0 for i, (_, end) in zip(ids, enc.offsets, strict=True)]
        if not any(scored):
            raise ValueError("Empty evaluation completion")
        targets.append(scored + padding)
    x = torch.tensor(inputs, device=device)
    y = torch.tensor(targets, device=device)
    with precision(device):
        logits = logits_for(model, x)
        nll = F.cross_entropy(logits.float().transpose(1, 2), y, ignore_index=0, reduction="none")
    scores = -nll.sum(-1)
    if not scores.isfinite().all():
        raise FloatingPointError("Nonfinite evaluation score")
    return scores.tolist()


def evaluate_file(task, subset, lines, model, tokenizer, device, batch_size, limit):
    stats = defaultdict(lambda: dict(examples=0, credit=0.0))
    rows = (candidates(task, json.loads(line), subset) for line in lines if line.strip())
    eligible = ((group, pairs) for group, pairs in rows if pairs)
    for examples in batched(islice(eligible, limit), batch_size):
        flat = [pair for _, pairs in examples for pair in pairs]
        scores = []
        for chunk in batched(flat, batch_size):
            scores.extend(log_likelihoods(model, tokenizer, chunk, device))
        offset = 0
        for group, pairs in examples:
            choices = scores[offset:offset + len(pairs)]
            offset += len(pairs)
            top = max(choices)
            counter = stats[group]
            counter["examples"] += 1
            counter["credit"] += (choices[0] == top) / choices.count(top)
    if not stats:
        raise ValueError(f"No scorable examples in {task}/{subset}")
    for counter in stats.values():
        counter["accuracy"] = counter["credit"] / counter["examples"]
    return stats


def summarize(files, coverage):
    groups = {group: counts for file_groups in files.values() for group, counts in file_groups.items()}
    # Macro-average groups within a file, then files. For Entity Tracking
    # this gives equal weight to operation counts, then to the three splits.
    accuracy = mean(mean(c["accuracy"] for c in gs.values()) for gs in files.values())
    return dict(coverage=coverage, accuracy=accuracy, examples=sum(c["examples"] for c in groups.values()),
                groups=groups)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=BACKENDS, help="require this backend (default: infer from checkpoint)")
    p.add_argument("--blimp-paradigm", help="score only this BLiMP paradigm, e.g. adjunct_island")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer.json"))
    p.add_argument("--out", type=Path, default=Path("eval_results.json"))
    p.add_argument("--cache-dir", type=Path, default=Path("eval_data"))
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--batch-size", type=int, default=16, help="maximum candidate sequences per forward")
    p.add_argument("--fast", action="store_true", help="use FAST data for all three tasks")
    p.add_argument("--limit-per-file", type=int, help="score the first N eligible rows of each file")
    args = p.parse_args()
    if min(args.batch_size, args.limit_per_file if args.limit_per_file is not None else 1) < 1:
        p.error("Batch size and row limit must be positive")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if hashlib.sha256(args.tokenizer.read_bytes()).hexdigest() != ckpt["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from the one used for training")
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.encode_special_tokens = True
    device = select_device(args.device)
    backend = checkpoint_backend(args.backend, ckpt)
    model = build_model(backend, config=ckpt["config"], device=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    results = dict(dataset=REPO, revision=REVISION, checkpoint=str(args.ckpt), step=ckpt["step"],
                   temperature=1.0, backend=backend, limit_per_file=args.limit_per_file, tasks={})
    del ckpt
    split = "fast_eval" if args.fast else "full_eval"
    folders = {"blimp": "blimp_fast" if args.fast else "blimp_filtered",
               "entity_tracking": "entity_tracking_fast" if args.fast else "entity_tracking"}
    base = f"evaluation_data/{split}"
    patterns = [f"{base}/{folder}/*.jsonl" for folder in folders.values()] + [EWOK]
    if args.blimp_paradigm:
        if not all(c.isalnum() or c == "_" for c in args.blimp_paradigm):
            p.error("BLiMP paradigm must be a file stem containing letters, digits, or underscores")
        folders = {"blimp": folders["blimp"]}
        patterns = [f"{base}/{folders['blimp']}/{args.blimp_paradigm}.jsonl"]
    root = Path(snapshot_download(REPO, repo_type="dataset", revision=REVISION,
                                  allow_patterns=patterns, cache_dir=args.cache_dir))
    scoring = model, tok, device, args.batch_size, args.limit_per_file
    for task, folder in folders.items():
        files = {}
        paths = sorted((root / base / folder).glob("*.jsonl"))
        expected = 67 if task == "blimp" else (1 if args.fast else 3)
        if args.blimp_paradigm:
            paths = [path for path in paths if path.stem == args.blimp_paradigm]
            expected = 1
        if len(paths) != expected:
            raise ValueError(f"Expected {expected} {task} files, found {len(paths)}")
        for path in tqdm(paths, desc=task):
            with path.open(encoding="utf-8") as lines:
                files[path.stem] = evaluate_file(task, path.stem, lines, *scoring)
        results["tasks"][task] = summarize(files, args.blimp_paradigm or split)
    if not args.blimp_paradigm:
        files = {}
        with ZipFile(root / EWOK) as archive:
            members = sorted(name for name in archive.namelist() if name.endswith(".jsonl"))
            if len(members) != 11:
                raise ValueError("Expected all 11 EWoK domains in the FAST archive")
            for name in tqdm(members, desc="ewok"):
                key = Path(name).stem
                with archive.open(name, pwd=b"BabyLM2025") as lines:
                    files[key] = evaluate_file("ewok", key, lines, *scoring)
        results["tasks"]["ewok"] = summarize(files, "fast_eval")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out)
    for task, result in results["tasks"].items():
        print(f"{task}: {result['accuracy']:.2%} ({result['examples']} examples, {result['coverage']})")


if __name__ == "__main__":
    main()

"""Prepare the pinned BabyLM train/dev streams. A row is 512 prediction targets."""
import hashlib
import json
import tempfile
from itertools import batched
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tqdm import tqdm

TRAIN = ("BabyLM-community/BabyLM-2026-Strict-Small", "c92ab16b4f08858304b0815706065b3354d8fc0a", "*.train.txt")
DEV = ("BabyLM-community/BabyLM-dev", "169f42e32d0aaf65ec6b91d55bafad27a3afc729", "*.dev")
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
WIDTH = 512


def fetch(repo, revision, pattern):
    root = Path(snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns=pattern))
    files = sorted(root.glob(pattern))
    if len(files) != 6:
        raise ValueError(f"Expected six source files in {root}, found {len(files)}")
    return files


def lines(path):
    with path.open(encoding="utf-8") as src:
        for line in src:
            text = " ".join(line.split())
            if text:
                yield text


def train_tokenizer(files):
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=16384, min_frequency=2, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator((text for path in files for text in lines(path)), trainer)
    if tok.get_vocab_size() != 16384 or [tok.token_to_id(s) for s in SPECIALS] != list(range(4)):
        raise ValueError("Unexpected tokenizer vocabulary or special IDs")
    tok.encode_special_tokens = True  # Literal corpus text spelling a special is ordinary text.
    return tok


def pack(files, tok, dest, split):
    # ByteLevel places the first byte of each ASCII space at Ġ. Normalized lines
    # have exactly one space between words. Count each word at its first token.
    space = np.array([tok.id_to_token(i).startswith("Ġ") for i in range(tok.get_vocab_size())])
    words_by_pack, sources = [], {}
    total = 0
    with (dest / f"{split}.bin").open("wb") as stream:
        for path in tqdm(files, desc=split):
            words = tokens = nonempty = 0
            for batch in batched(lines(path), 512):
                encoded = tok.encode_batch(list(batch), add_special_tokens=False)
                rows = [e.ids + [2] for e in encoded]
                ids = np.asarray([i for row in rows for i in row], dtype="<u2")
                starts = space[ids]
                starts[np.cumsum([0] + [len(r) for r in rows[:-1]])] = True
                batch_words = sum(len(s.split()) for s in batch)
                if starts.sum() != batch_words:
                    raise ValueError(f"Word accounting mismatch in {path.name}")
                pack_ids = (total + np.flatnonzero(starts)) // WIDTH
                first = total // WIDTH
                counts = np.bincount(pack_ids - first, minlength=(total + len(ids) - 1) // WIDTH - first + 1)
                if total % WIDTH:
                    counts[0] += words_by_pack.pop()
                words_by_pack.extend(counts.tolist())
                ids.tofile(stream)
                total += len(ids)
                tokens += len(ids)
                words += batch_words
                nonempty += len(batch)
            sources[path.name] = dict(words=words, tokens=tokens, eos=nonempty)
        padding = -total % WIDTH
        np.zeros(padding, dtype="<u2").tofile(stream)
    if split == "train":
        np.save(dest / "train_words.npy", np.asarray(words_by_pack, dtype="<u2"))
    return dict(words=sum(words_by_pack), tokens=total, padding=padding,
                packs=len(words_by_pack), sources=sources)


def main():
    dest = Path("data")
    if dest.exists():
        raise SystemExit("data/ already exists. Reuse it, or move it aside before preparing again.")
    train_files, dev_files = fetch(*TRAIN), fetch(*DEV)
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        tok = train_tokenizer(train_files)
        tok.save(str(stage / "tokenizer.json"))
        manifest = dict(seq_len=WIDTH, vocab_size=tok.get_vocab_size(),
                        tokenizer_sha256=hashlib.sha256((stage / "tokenizer.json").read_bytes()).hexdigest())
        for split, files, pin in [("train", train_files, TRAIN), ("dev", dev_files, DEV)]:
            manifest[split] = dict(repo=pin[0], revision=pin[1], **pack(files, tok, stage, split))
        if manifest["train"]["words"] != 10_000_000:
            raise ValueError("Pinned training corpus should contain exactly 10M whitespace words")
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(dest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

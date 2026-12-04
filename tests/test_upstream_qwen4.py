import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backends import build_model, checkpoint_config
from train import save_checkpoint

pytest.importorskip("transformers", reason="install requirements-upstream-qwen4.txt for upstream tests")
BACKEND = "upstream-qwen4"


@pytest.fixture(autouse=True)
def cpu_only():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(17)
    try:
        with torch.device("cpu"):
            yield
    finally:
        torch.set_num_threads(threads)


def test_full_model_and_qsa_mask_at_512():
    from transformers import Qwen4ForCausalLM

    model = build_model(BACKEND, device="cpu").eval()
    assert type(model) is Qwen4ForCausalLM
    assert sum(p.numel() for p in model.parameters()) == 36_175_788
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert model.config.layer_types == (["linear_attention"] * 3 + ["indexed_attention"]) * 3
    assert all(p.device.type == "cpu" for p in model.parameters())

    masks = []
    for layer in model.model.layers:
        if layer.layer_type == "indexed_attention":
            layer.self_attn.indexer.register_forward_hook(lambda _, args, mask: masks.append(mask))
    ids = torch.randint(4, model.config.vocab_size, (1, 512), device="cpu")
    with torch.no_grad():
        logits = model(ids).logits
    assert torch.isfinite(logits).all()
    expected = torch.ones(512, 512, dtype=torch.bool, device="cpu").tril()[None, None]
    assert len(masks) == 3
    assert all(torch.equal(mask, expected) for mask in masks)


def test_lm_gradients_and_strict_causality():
    model = build_model(BACKEND, device="cpu")
    ids = torch.randint(4, model.config.vocab_size, (1, 81), device="cpu")
    cut = 67  # Inside a QSA block and across a DeltaNet chunk boundary.
    changed = ids.clone()
    changed[:, cut:] = (changed[:, cut:] + 1) % model.config.vocab_size
    with torch.no_grad():
        expected = model(changed).logits[:, :cut].clone()

    embeds = model.model.embed_tokens(ids)
    embeds.retain_grad()
    logits = model(inputs_embeds=embeds).logits
    assert torch.equal(logits[:, :cut], expected)
    targets = ids[:, 1:cut + 1]
    loss = F.cross_entropy(logits[:, :cut].transpose(1, 2), targets)
    loss.backward()
    assert torch.count_nonzero(embeds.grad[:, cut:]) == 0
    assert torch.count_nonzero(embeds.grad[:, :cut]) > 0

    disconnected = set()
    for name, param in model.named_parameters():
        if param.grad is None:
            disconnected.add(name)
        else:
            assert torch.isfinite(param.grad).all() and torch.count_nonzero(param.grad) > 0, name
    assert disconnected == {
        f"model.layers.{i}.self_attn.indexer.{suffix}.weight"
        for i in (3, 7, 11) for suffix in ("index_qk_proj", "q_layernorm", "k_layernorm")
    }


def test_indexer_scores_before_hard_selection():
    # Probe the actual scores supplied to topk. Their values never reach the LM loss.
    from torch.overrides import TorchFunctionMode

    class CaptureTopK(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.topk:
                scores.append(args[0])
            return func(*args, **(kwargs or {}))

    model = build_model(BACKEND, device="cpu")
    x = model.model.embed_tokens(torch.arange(16, device="cpu")[None])
    positions = torch.arange(16, device="cpu").view(1, 1, -1)
    rope = model.model.rotary_emb(x, positions)
    mask = torch.ones(1, 1, 16, 16, dtype=torch.bool, device="cpu").tril()
    for i in (3, 7, 11):
        indexer = model.model.layers[i].self_attn.indexer
        scores = []
        with CaptureTopK():
            selection = indexer(x.detach(), rope, mask, cache=None)
        assert torch.equal(selection, mask) and not selection.requires_grad
        assert len(scores) == 13  # Positions with at least one complete four-token block.
        scores[-1].sum().backward()
        for name, param in indexer.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), name
            assert torch.count_nonzero(param.grad) > 0, name


def test_checkpoint_parity(tmp_path):
    model = build_model(BACKEND, device="cpu").eval()
    ids = torch.arange(17, device="cpu")[None]
    with torch.no_grad():
        expected = model(ids).logits
    path = tmp_path / "model.pt"
    config = checkpoint_config(model)
    save_checkpoint(path, dict(backend=BACKEND, config=config, model=model.state_dict()))
    del model
    saved = torch.load(path, map_location="cpu", weights_only=True)
    restored = build_model(saved["backend"], config=saved["config"], device="cpu").eval()
    restored.load_state_dict(saved["model"], strict=True)
    assert checkpoint_config(restored) == config
    assert restored.lm_head.weight is restored.model.embed_tokens.weight
    with torch.no_grad():
        torch.testing.assert_close(restored(ids).logits, expected, atol=1e-6, rtol=0)


def test_train_resume_and_eval_cli(tmp_path):
    from eval import REPO, REVISION

    # A local tokenizer, two train packs, one dev pack and an offline Hub snapshot.
    tok = Tokenizer(models.WordLevel({"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3,
                                      "cats": 4, "run": 5, "runs": 6}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = tmp_path / "tokenizer.json"
    tok.save(str(tokenizer))
    pack = np.array([4, 5, 2, 4, 6, 2, 4, 5], dtype="<u2")
    manifest = dict(seq_len=len(pack), vocab_size=tok.get_vocab_size(),
                    tokenizer_sha256=hashlib.sha256(tokenizer.read_bytes()).hexdigest())
    for split, count in (("train", 2), ("dev", 1)):
        np.tile(pack, count).tofile(tmp_path / f"{split}.bin")
        manifest[split] = dict(packs=count, tokens=count * len(pack), padding=0)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    out = tmp_path / "run"
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def cli(script, *args):
        subprocess.run([sys.executable, ROOT / script, "--device", "cpu", *args],
                       cwd=tmp_path, env=env, check=True)

    cli("train.py", "--backend", BACKEND, "--data-dir", tmp_path, "--out-dir", out,
        "--epochs", "1", "--batch-size", "1", "--grad-accum", "1", "--max-steps", "1")
    cli("train.py", "--resume", out / "last.pt", "--data-dir", tmp_path, "--max-steps", "2")
    history = [json.loads(row) for row in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in history] == [1, 2]
    assert all(np.isfinite(r["dev_nll"]) for r in history)

    cache = tmp_path / "hub"
    snapshot = cache / ("datasets--" + REPO.replace("/", "--")) / "snapshots" / REVISION
    blimp = snapshot / "evaluation_data" / "full_eval" / "blimp_filtered" / "fixture.jsonl"
    blimp.parent.mkdir(parents=True)
    blimp.write_text(json.dumps({"sentence_good": "cats run", "sentence_bad": "cats runs"}) + "\n")
    output = tmp_path / "result.json"
    cli("eval.py", "--ckpt", out / "last.pt", "--tokenizer", tokenizer, "--cache-dir", cache,
        "--out", output, "--blimp-paradigm", "fixture", "--limit-per-file", "1")
    result = json.loads(output.read_text())
    assert result["backend"] == BACKEND and result["step"] == 2
    assert result["tasks"]["blimp"]["examples"] == 1
    assert 0 <= result["tasks"]["blimp"]["accuracy"] <= 1

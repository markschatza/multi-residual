import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import (
    CausalSelfAttention, GatedDeltaNet, GatedResidual, Qwen4HybridConfig,
    Qwen4HybridLM, delta_chunks, serial_delta_rule,
)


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


def tiny(n_streams=4):
    return Qwen4HybridConfig(n_layers=4, d_model=64, n_heads=2, intermediate_size=192,
                             vocab_size=128, max_seq_len=80, n_streams=n_streams)


@pytest.mark.parametrize("streams,count", [(1, 31_157_292), (4, 31_194_348)])
def test_architecture(streams, count):
    model = Qwen4HybridLM(n_streams=streams)
    assert sum(p.numel() for p in model.parameters()) == count
    assert model.lm_head.weight is model.embed.weight
    assert len(model.blocks) == 12
    assert sum(isinstance(m, GatedResidual) for m in model.modules()) == (24 if streams == 4 else 0)
    for i, block in enumerate(model.blocks):
        if i in (3, 7, 11):
            assert isinstance(block.mixer, CausalSelfAttention)
        else:
            m = block.mixer
            assert isinstance(m, GatedDeltaNet)
            assert m.conv.groups == 1152 and m.conv.kernel_size == (4,)
            x = torch.randn(2, 384)
            assert (m.beta(x).sigmoid() == 0.5).all()
            torch.testing.assert_close((-F.softplus(m.log_alpha(x) - 4)).exp(),
                                       torch.full((2, 6), 0.98201379))


def test_initial_residual_matches_single_stream():
    single = Qwen4HybridLM(tiny(1))
    multi = Qwen4HybridLM(tiny())
    multi.load_state_dict(single.state_dict(), strict=False)
    ids = torch.randint(4, 128, (2, 34))
    torch.testing.assert_close(multi(ids), single(ids), atol=0, rtol=0)
    gate = multi.blocks[0].mixer_residual
    streams = torch.randn(2, 34, 4, 64)
    x = gate.read(streams)
    torch.testing.assert_close(x, streams.mean(-2), atol=0, rtol=0)
    assert torch.equal(gate.write(streams, x, x), streams + x.unsqueeze(-2))


@pytest.mark.parametrize("length", [1, 31, 32, 33, 97, 512])
@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-9), (torch.float32, 5e-5)])
def test_delta_oracle(length, dtype, atol):
    def rand(*shape):
        return torch.randn(*shape, dtype=dtype, device="cpu")

    shape = (1, 2, length)
    inputs = [F.normalize(rand(*shape, 64), dim=-1), F.normalize(rand(*shape, 64), dim=-1),
              rand(*shape, 64), -F.softplus(rand(*shape) - 4), rand(*shape).sigmoid(),
              rand(1, 2, 64, 64)]
    for x in inputs:
        x.requires_grad_()
    ref = serial_delta_rule(*inputs)
    actual = delta_chunks(*inputs)
    probes = [torch.randn_like(x) for x in ref]
    for a, b in zip(actual + torch.autograd.grad(actual, inputs, probes),
                    ref + torch.autograd.grad(ref, inputs, probes), strict=True):
        torch.testing.assert_close(a, b, atol=atol, rtol=0)


def test_whole_model_causality():
    model = Qwen4HybridLM(n_streams=4)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, GatedResidual):
                m.read_logits.normal_()
                m.write_scale.normal_()
    ids = torch.randint(4, 16384, (1, 68), device="cpu")
    cut = 37
    changed = ids.clone()
    changed[:, cut:] = (changed[:, cut:] + 1) % 16384
    with torch.no_grad():
        expected = model(changed)
    embeddings = []
    handle = model.embed.register_forward_hook(lambda _m, _args, out: embeddings.append(out))
    actual = model(ids)
    handle.remove()
    assert torch.equal(actual[:, :cut], expected[:, :cut])
    grad, = torch.autograd.grad(actual[:, :cut].square().mean(), embeddings[0])
    assert torch.count_nonzero(grad[:, cut:]) == 0
    assert torch.count_nonzero(grad[:, :cut]) > 0


@torch.no_grad()
def test_padding():
    model = Qwen4HybridLM(tiny()).eval()
    ids = torch.randint(4, 128, (1, 35), device="cpu")
    padded = torch.cat([F.pad(ids, (0, 8)), F.pad(ids, (8, 0))])
    result = model(padded, padded != 0)
    expected = model(ids)[0]
    for valid in [result[0, :35], result[1, 8:]]:
        torch.testing.assert_close(valid, expected, atol=2e-5, rtol=2e-5)


def test_overfit_60_steps():
    model = Qwen4HybridLM(tiny())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = torch.randint(4, 128, (2, 34), device="cpu")
    active = set()
    for step in range(60):
        opt.zero_grad(set_to_none=True)
        scores = model(batch[:, :-1])
        loss = F.cross_entropy(scores.flatten(0, 1), batch[:, 1:].flatten())
        if step == 0:
            initial = loss.item()
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), name
            if torch.count_nonzero(param.grad):
                active.add(name)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    assert loss.item() < initial * 0.5
    for part in (".write_features.", ".read_logits", ".write_scale", ".conv.",
                 ".beta.", ".log_alpha.", ".out_gate."):
        assert any(part in name for name in active), part
    gate = model.blocks[0].mixer_residual
    x = model.embed(batch)
    written = gate.write(x.unsqueeze(-2).expand(-1, -1, 4, -1), x, x)
    assert not torch.equal(written[:, :, 0], written[:, :, 1])

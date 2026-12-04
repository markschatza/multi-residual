"""Build randomly initialized decoders and round-trip their checkpoint configurations."""
from dataclasses import asdict

import torch

from models import Qwen4HybridConfig, Qwen4HybridLM

BACKENDS = ("custom", "upstream-qwen4")


def checkpoint_backend(requested, checkpoint):
    if checkpoint is None:
        return requested or "custom"
    # Checkpoints written before the backend flag always contain the custom model.
    saved = checkpoint.get("backend", "custom")
    if saved not in BACKENDS or requested not in (None, saved):
        raise ValueError(f"Checkpoint backend {saved!r} is incompatible with --backend {requested!r}")
    return saved


def build_model(backend, *, config=None, vocab_size=16384, seq_len=512, n_streams=4, device="cpu"):
    if backend == "custom":
        cfg = Qwen4HybridConfig(**config) if config is not None else Qwen4HybridConfig(
            n_streams=n_streams, vocab_size=vocab_size, max_seq_len=seq_len)
        return Qwen4HybridLM(cfg).to(device)
    if backend != "upstream-qwen4":
        raise ValueError(f"Unknown backend {backend!r}")

    from transformers import Qwen4ForCausalLM, Qwen4TextConfig

    if config is None:
        cfg = Qwen4TextConfig(
            vocab_size=vocab_size, hidden_size=384, num_hidden_layers=12,
            num_attention_heads=6, num_key_value_heads=2, head_dim=64, intermediate_size=1152,
            hc_count=n_streams, hc_lowrank=64, full_attention_interval=4,
            linear_conv_kernel_dim=4, linear_num_key_heads=6, linear_num_value_heads=6,
            linear_key_head_dim=64, linear_value_head_dim=64,
            indexer_n_heads=6, indexer_kv_heads=1, indexer_head_dim=64,
            indexer_budget=512, indexer_compress_ratio=4,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
            max_position_embeddings=seq_len, pad_token_id=0, bos_token_id=1, eos_token_id=2,
            tie_word_embeddings=True, use_cache=False, attn_implementation="sdpa",
        )
    else:
        cfg = Qwen4TextConfig.from_dict(config)
    model = Qwen4ForCausalLM(cfg).to(device)
    # Device transfers can replace Parameter objects. Tie before building AdamW.
    model.tie_weights()
    return model


def checkpoint_config(model):
    if isinstance(model, Qwen4HybridLM):
        return asdict(model.cfg)
    config = model.config.to_dict()
    # Transformers excludes the selected attention implementation from to_dict().
    config["attn_implementation"] = model.config._attn_implementation
    return config


def context_length(model):
    if isinstance(model, Qwen4HybridLM):
        return model.cfg.max_seq_len
    return model.config.max_position_embeddings


def logits_for(model, inputs):
    output = model(inputs)
    return output if isinstance(output, torch.Tensor) else output.logits

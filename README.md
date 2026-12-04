# BabyLM Strict-Small hybrid decoder

Train a causal language model on the 10M-word BabyLM 2026 Strict-Small corpus. The default `custom` backend provides matched four-stream and one-stream models. The `upstream-qwen4` backend runs the randomly initialized Transformers text decoder with the same packed targets, trainer and evaluator.

## Upstream Qwen 4

The branch pins Transformers commit `e5f7ee364564d7ab48ae13507bbbb7bd4326fbda` and imports its `Qwen4ForCausalLM` directly. Both model source files carry the notice “Copyright 2026 The Qwen Team and The HuggingFace Inc. team. All rights reserved.” The package preserves those headers and its Apache-2.0 license. [Model source](https://github.com/huggingface/transformers/blob/e5f7ee364564d7ab48ae13507bbbb7bd4326fbda/src/transformers/models/qwen4/modeling_qwen4.py) · [Configuration](https://github.com/huggingface/transformers/blob/e5f7ee364564d7ab48ae13507bbbb7bd4326fbda/src/transformers/models/qwen4/configuration_qwen4.py) · [License](https://github.com/huggingface/transformers/blob/e5f7ee364564d7ab48ae13507bbbb7bd4326fbda/LICENSE)

Use a separate Python 3.12+ environment for upstream. The pin requires newer Tokenizers and Hugging Face Hub versions than the custom environment. Use PyTorch 2.8+ for QSA’s int32 scatter indices. The full CPU suite ran on 2.11.0+cpu, and the 512-token mask and backward/causality checks also passed on 2.8.0+cpu. The following commands reuse an image's existing PyTorch and prepared data. Run `python prep.py` first if you need the corpus.

```bash
python3 -m venv --system-site-packages .venv/upstream
source .venv/upstream/bin/activate
python -m pip install -r requirements-upstream-qwen4.txt
CUDA_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" python train.py --device cpu --backend upstream-qwen4
CUDA_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" python eval.py --device cpu \
  --ckpt runs/upstream-qwen4-s4-seed17/best.pt --fast --blimp-paradigm adjunct_island --limit-per-file 1
```

On a CUDA cloud image, select `--device cuda` with the accelerator visible. Training saves the backend, resolved text config, SDPA implementation and weights. Resume and evaluation infer the backend from the checkpoint. Older checkpoints load as `custom`.

| Upstream text configuration for the standard packs | Value |
| --- | --- |
| Vocabulary, context, special IDs | 16,384 tokens, 512 positions, pad/BOS/EOS = 0/1/2, tied embeddings |
| Backbone | 12 layers, width 384, SiLU MLP width 1,152, initialization std 0.02, RMSNorm epsilon 1e-6 |
| Layer schedule | `full_attention_interval=4` resolves to indexed attention at zero-based layers 3, 7 and 11, with nine linear-attention layers |
| Indexed attention | 6 query heads, 2 K/V heads, head dimension 64, full default RoPE with theta 10,000, no projection bias, zero attention dropout |
| QSA indexer | 6 query heads, 1 key head, head dimension 64, token budget 512, compression ratio 4 |
| DeltaNet | 6 key heads and 6 value heads, both dimension 64, convolution width 4, default SiLU output gate |
| Hyper-connections | 4 streams, mixer rank 64 |
| Execution | SDPA, cache disabled for full-sequence training and scoring |
| Unique parameters | **36,175,788**, counting the tied matrix once |

**Indexed attention at 512 tokens.** For each query the indexer mean-pools visible keys in complete groups of four, normalizes and rotates the pooled keys, scores blocks, then selects up to 128 whole blocks plus the visible tail of 0–3 tokens. At length 512 all complete blocks fit. All three measured masks matched the dense causal triangle at every query. The code still computes scores and top-k per query, scatters a Boolean mask, and runs grouped-query attention with Q/K RMSNorm, RoPE and a sigmoid output gate. Pruning first becomes possible at 516 visible tokens, when 129 complete blocks compete for 128 slots. Only the integer top-k indices enter the mask. The LM loss therefore leaves the indexer projection and both indexer norms without gradients. A separate test probes their gradients from the pre-selection scores. [Upstream indexer and attention](https://github.com/huggingface/transformers/blob/e5f7ee364564d7ab48ae13507bbbb7bd4326fbda/src/transformers/models/qwen4/modeling_qwen4.py#L128-L371)

**Gated residuals.** Each token begins with four copies of its embedding. Before each mixer and MLP, `Qwen4TextGatedResidual` RMS-normalizes each stream and uses a rank-64 down/SiLU/up projection followed by a sigmoid to weight each feature of each stream. It averages those weighted features for the sublayer input. A separate projection produces one injection weight per stream, `2 × sigmoid(projection / 4)`, to add the sublayer output back to the original streams. A final read-only mixer combines the streams for the tied LM head. [Upstream gated residual and decoder](https://github.com/huggingface/transformers/blob/e5f7ee364564d7ab48ae13507bbbb7bd4326fbda/src/transformers/models/qwen4/modeling_qwen4.py#L916-L1014)

**DeltaNet and devices.** At length 512 the CPU reference runs a causal depthwise convolution and eight 64-token chunks of the gated delta recurrence per linear-attention layer. It L2-normalizes Q/K, learns the update strength and decay, then applies per-head RMSNorm and a SiLU output gate. CPU verification used FP32. Upstream can dispatch to compatible `flash-linear-attention` and `causal-conv1d` packages on CUDA. These accelerators are optional, and CUDA execution was outside this verification. [Upstream DeltaNet](https://github.com/huggingface/transformers/blob/e5f7ee364564d7ab48ae13507bbbb7bd4326fbda/src/transformers/models/qwen4/modeling_qwen4.py#L729-L914) · [Kernel dispatch](https://github.com/huggingface/transformers/blob/e5f7ee364564d7ab48ae13507bbbb7bd4326fbda/src/transformers/integrations/hub_kernels.py#L543-L630)

## Train the custom model on a cloud H100 or A100

Start in the repository root on a single-GPU Linux image with Python 3.12+ and a working PyTorch 2.5+ installation for the image's CUDA runtime. The virtual environment below reuses that installation.

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
python prep.py
python train.py --n-streams 4
python eval.py --ckpt runs/s4-seed17/best.pt
```

The default run uses seed 17, six epochs (60M training-word exposures), AdamW at a constant 3e-4, eight packs per microbatch, and four microbatches per optimizer step. The trainer uses BF16 autocast on capable CUDA devices and FP32 on CPU. It evaluates token-weighted dev NLL over the full dev split halfway through each epoch, at its end, and when stopping early. It writes `best.pt`, `last.pt`, and `metrics.jsonl` under the run directory. Both checkpoints include the architecture and tokenizer fingerprint.

```bash
# Train the matched single-stream baseline in its own directory.
python train.py --n-streams 1

# Stop after two optimizer updates, then continue the same run.
python train.py --device cuda --n-streams 4 --seed 23 --epochs 6 \
  --batch-size 4 --grad-accum 8 --lr 3e-4 --out-dir runs/trial --max-steps 2
python train.py --device cuda --resume runs/trial/last.pt --epochs 6

# Measure cloud training throughput, including startup and compilation.
python train.py --device cuda --compile --bench --max-steps 10
```

Resume restores AdamW, the epoch permutation and cursor, metrics history, and the original run settings. `--max-steps` counts absolute optimizer updates. Benchmark mode uses training packs and skips dev scoring and checkpoint writes.

## Custom model

| Component | Configuration |
| --- | --- |
| Backbone | 12 pre-RMSNorm layers, width 384, 6 heads × 64, 512-token context |
| DeltaNet | Layers 0–2, 4–6, 8–10. Causal depthwise convolution of width 4, SiLU, L2-normalized Q/K, learned decay and delta-update strength, per-head RMSNorm and SiLU output gate |
| Attention | Layers 3, 7, 11. Full causal scaled dot-product attention, RoPE base 10,000 and sigmoid output gate |
| MLP and norms | SwiGLU with intermediate width 1,152. RMSNorm uses FP32 reductions and epsilon 1e-5 |
| Vocabulary | 16,384 byte-level BPE tokens, tied embedding and output weights |
| Four streams | **31,194,348** trainable parameters |
| One stream | **31,157,292** trainable parameters |

Each token starts with four copies of its embedding. Before each mixer and MLP, a learned softmax over streams produces one width-384 input. The sublayer runs once. Each stream then adds the output with its own token-conditioned gate, `1 + tanh(scale × feature)`. Zero initial scales give exact unit writes. Independent feature projections allow the streams to diverge during training. The final readout averages the streams before normalization. Setting `--n-streams 1` uses ordinary residual additions throughout.

DeltaNet decays its matrix state, corrects the stored value at the current key, then reads the updated state with the query. The training path computes the recurrence in 32-token chunks in FP32. The serial reference and chunked implementation both preserve FP64 for numerical tests.

## Data preparation

`prep.py` trains BPE on the six training sources. It normalizes whitespace, appends EOS after each nonempty source line, and packs continuous little-endian uint16 targets into 512-token rows in `data/train.bin` and `data/dev.bin`. Training prepends BOS to each shifted input row. Padding at the end of a split contributes zero loss. The manifest records source counts, revisions, and the tokenizer hash. Preparation publishes the directory after both splits finish. Reuse an existing prepared directory for subsequent runs.

| Split | Words | Targets before padding | Packs |
| --- | ---: | ---: | ---: |
| Train | 10,000,000 | 15,768,357 | 30,798 |
| Dev | 10,418,979 | 16,589,964 | 32,403 |

Sources are locked to the [Strict-Small training revision](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small/tree/c92ab16b4f08858304b0815706065b3354d8fc0a) and [dev revision](https://huggingface.co/datasets/BabyLM-community/BabyLM-dev/tree/169f42e32d0aaf65ec6b91d55bafad27a3afc729).

## Zero-shot evaluation

`eval.py` loads the checkpoint and matching tokenizer, scores candidates directly with PyTorch at temperature 1, and writes `eval_results.json`. It downloads the selected files into `eval_data/`. Default coverage is full filtered BLiMP (67 paradigms), full Entity Tracking (three splits), and FAST EWoK (11 domains). FAST is the EWoK subset distributed at the pinned revision. [Evaluation data](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Evals/tree/8d52da9424a9ff30b9e8266c4f751aba9c504233)

| Task | Decision |
| --- | --- |
| BLiMP | Compare summed token log probabilities of the grammatical and ungrammatical sentences. |
| Entity Tracking | Rank candidate completions given the box history. The first option is correct. Skip items with “nothing” in any option, following the strict evaluator. |
| EWoK | Compare the conditional log probability of Target1 under Context1 and Context2. Context1 is correct. |

Scores use BOS and character offsets to identify completion tokens. Ties receive fractional credit. Accuracy is macro-averaged across paradigms or domains. Entity Tracking averages operation-count accuracies within each split before averaging splits. The JSON includes per-group counts, coverage and any sample limit. [Reference task definitions](https://github.com/babylm-org/babylm-eval/blob/6f825c291e2c4c78ad33b1935fd64d45f52642dc/strict/evaluation_pipeline/sentence_zero_shot/read_files.py)

```bash
# Sample one eligible example per FAST file and keep the full results separate.
python eval.py --ckpt runs/s4-seed17/best.pt --fast --limit-per-file 1 \
  --out runs/s4-seed17/eval_smoke.json
```

## CPU verification

```bash
CUDA_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" .venv/bin/pytest -q tests/test_models.py
```

The suite checks both parameter counts and weight tying, identity residual initialization, FP64 and FP32 recurrence outputs and gradients, strict prefix causality, padding, and a 60-step four-stream overfit.

In the upstream environment, run both suites on CPU. The upstream suite checks the 512-token QSA masks, gradient connectivity, strict causality, checkpoint parity, a two-step train/resume run and single-example BLiMP scoring.

```bash
CUDA_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" .venv/upstream/bin/python -m pytest -q tests/test_upstream_qwen4.py tests/test_models.py
```

# BabyLM Strict-Small hybrid decoder

Train a 31.2M-parameter causal language model on the 10M-word BabyLM 2026 Strict-Small corpus. The four-stream Qwen 4–style model and the one-stream Qwen 3.5–style baseline share the same attention, MLP, tokenizer, and training schedule.

## Train on a cloud H100 or A100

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

## Model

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

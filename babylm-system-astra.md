# BabyLM 2026 Strict-Small · two residual lanes at 26M parameters

**Build A, B and C. Make C versus B the primary experiment.** Both hybrids run the same local attention, gated delta update and shared MLP at every layer. B merges the two updates immediately. C lets the next layer read each lane separately. A measures whether the resulting system is competitive with a tuned, full-attention decoder. Compare at equal training-word exposure, then report the GPU time each model needed.

**Run the first complete A/B/C seed on the RX 7900 GRE.** A short prototype on this machine sustained 77.6k, 42.8k and 39.4k synthetic training targets/s, respectively. The specified tokenizer produces **166,617,170 targets over ten epochs**. Allow **4.1–6.6 hours for the three training runs together**, including a provisional validation/checkpoint allowance. Preparation, tuning and the official evaluation suite have separate costs. Those measurements establish feasibility. The spending decision depends on held-out learning curves.

## 1. System and repository

Use one single-GPU causal-LM trainer, one data manifest and one architecture selected by configuration. The following is the proposed implementation tree. The CLI examples below are its acceptance contract.

```text
multi-residual/
  prep.py                   # fetch pinned files, train tokenizer, pack data, write word offsets
  models.py                 # HF config, backbone, causal head, A/B/C, serial and chunk delta
  train.py                  # optimizer, data cursor, exact exposures, --bench, resume, HF export
  eval.py                   # dev NLL, paired reports, local HF revisions, official runner
  configs/
    strict-small.toml       # common data, seed list, optimizer, precision, schedule, metrics
    a.toml  b.toml  c.toml  # architecture overlays, no private data or training schedules
  env/                      # prep, ROCm, CUDA and official-eval dependency locks
  tests/test_system.py      # oracle, gradients, packing, parity, symmetry, HF reload, resume
  vendor/babylm-eval/       # checkout pinned below
  data/                     # raw/{train,dev}, tokenizer/, packed/, manifest.json
  runs/<arm>-<seed>/         # frozen config, metrics.jsonl, recovery.pt, HF revisions, eval/
  results/                  # pilot.json, paired.csv, downstream.csv, budget.jsonl
```

```bash
python prep.py --config configs/strict-small.toml
python -m pytest -q tests/test_system.py
python train.py --config configs/strict-small.toml --model configs/c.toml --seed 17 --bench
python train.py --config configs/strict-small.toml --model configs/a.toml --seed 17
python eval.py dev --run runs/a-17 --all-revisions
python eval.py official --run runs/a-17 --suite full-and-fast
python eval.py paired --runs runs --pilot-seed 17
```

Repeat the same train/eval entry points for B and C. Store source revision or source-tree hash, data/tokenizer/pack hashes, optimizer recipe, seed, environment, device, precision and backend in each run. Log optimizer step, LR, whitespace words seen, valid targets, summed train/dev NLL and denominator, elapsed training and total time, peak allocated/reserved VRAM, grad norm and checkpoint digest. Keep one rotating resumable checkpoint and the 19 weights-only exports. Write a temporary file and atomically rename it after a successful optimizer step. Restore optimizer, scheduler, scaler if used, RNGs, permutation and cursor together. A resumed job must reproduce the next batch IDs and word count.

## 2. Corpus, tokenizer and official evaluation

### Inputs and exposure accounting

| Input | Pinned release | Use |
|---|---|---|
| [2026 Strict-Small corpus](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small) | `c92ab16b4f08858304b0815706065b3354d8fc0a` | All six `*.train.txt` files. Only input to tokenizer fitting and LM pretraining. |
| [BabyLM development corpus](https://huggingface.co/datasets/BabyLM-community/BabyLM-dev) | `169f42e32d0aaf65ec6b91d55bafad27a3afc729` | Six corresponding `*.dev` files, read-only for loss measurement. |
| [Official babylm-eval](https://github.com/babylm-org/babylm-eval) | `6f825c291e2c4c78ad33b1935fd64d45f52642dc` | English `strict/` pipeline with backend `causal` and track `strict-small`. |
| [2026 Strict evaluation assets](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Evals) | `8d52da9424a9ff30b9e8266c4f751aba9c504233` | Official full/fast tasks, plus the separately prepared assets below. |

The track allows up to **10M corpus words and 100M cumulative training words**, counting repeated exposures. For this teacher-forced, text-only system, count original whitespace-separated words. Track BPE IDs, EOS and padding separately. The official intermediate checkpoints are at 1, 2, …, 9, 10, 20, …, 100 million **words seen**. The 2026 competition deadline has passed. This plan reproduces the benchmark, and any later leaderboard entry is post-competition. [Training rules §§4.2 and 4.6](https://arxiv.org/html/2602.20092v2) · [Challenge timeline](https://babylm.github.io/timeline.html)

**Measured tokenizer recipe.** Use Hugging Face `tokenizers==0.22.2` for preparation. Read files in lexical filename order, decode UTF-8 strictly, skip blank lines and map each remaining line to `" ".join(line.split())`. Preserve case, accents and punctuation. Train byte-level BPE from scratch with `ByteLevel(add_prefix_space=False, use_regex=True)`, the full 256-byte initial alphabet, byte-level decoder, minimum frequency 2, vocab 8,192 **including** `<pad>, <bos>, <eos>, <unk>` at IDs 0–3. No additional normalizer. Encode lines without automatically adding special tokens, append one EOS per nonempty line. Save and hash the resulting tokenizer once for all seeds. At HF export give the fast tokenizer a BOS-only single-sequence template and a BOS/A/EOS/B pair template, with `add_special_tokens=False` still returning raw IDs. Test its offsets, single/pair handling, whitespace and special IDs in the evaluator's tokenizer version.

These are counts from an actual tokenizer fit and encoding pass. The local source files matched the Git/LFS object digests at the pinned HF revision. The difference from the suggested 100M–130M subword estimate matters even before adding EOS.

| Source (`.train.txt`) | Whitespace words | BPE IDs | Nonempty lines / EOS |
|---|---:|---:|---:|
| bnc_spoken | 762,073 | 1,017,225 | 65,220 |
| childes | 2,841,101 | 4,815,665 | 531,305 |
| gutenberg | 2,557,721 | 3,653,844 | 59,934 |
| open_subtitles | 2,282,877 | 3,502,907 | 386,046 |
| simple_wiki | 1,531,437 | 2,531,338 | 58,709 |
| switchboard | 24,791 | 36,632 | 2,892 |
| **One pass** | **10,000,000** | **15,557,611** | **1,104,106** |

**Packing.** Keep adjacent lines in source order and mark line ends with EOS. These plain-text files do not supply reliable document IDs. A line is a record, often a short utterance. Within a pack both mixers can see across its EOS markers. End a pack at a source change and reset **both** mixers at every pack. This preserves some neighboring discourse without treating a source file as a persistent recurrent state. Fix the maximum input length at 512. Length 1,024 would increase A's attention cost and would change the experiment.

Precompute consecutive packs of up to 512 target IDs, preferably ending at a whitespace-word boundary. For payload `p`, input is `[BOS] + p[:-1]` and targets are `p`, right padded with loss label `-100`. Every text ID and EOS is predicted once, including tails. Use the same alignment in training and dev loss. Store token-to-source-word ownership using character offsets and a word-completion bit. If a word exceeds one pack, split its tokens and count it once on completion. Keep such fragments consecutive. Shuffle packs without replacement per epoch using a seeded permutation shared by all arms. Use a memory-mapped uint16 ID array and indexed spans rather than millions of Python objects. Count unique source positions for exposure even when the same text appears twice at different positions.

At each 1M-word dev measurement boundary, split the next pack after the threshold word, keep its attached line EOS with it if applicable, flush the partial optimizer batch, and continue from the remainder with BOS. Preserve the original IDs and account for each piece once. Do the same at epoch end. Write the counters into every export and assert 10,000,000 words and 16,661,717 valid targets per complete epoch. Shuffling, batch tails and checkpoint restarts must conserve both totals. For validation, freeze a manifest of 1,024 dev packs chosen by lowest SHA-256 of `source/start_offset` within each source, allocating proportionally to dev pack count by largest remainder. Check for exact train-pack duplicates and exclude them from the validation selection. Use the full deduplicated dev manifest, including that fixed subset, for the final NLL check. Compute NLL in nats as total negative log likelihood divided by total valid targets, including EOS. Also report the six source-specific means. Never fit merges, update weights or choose thresholds on official downstream items.

### Running the 2026 evaluator

Implement `PretrainedConfig`, `PreTrainedModel` backbone and causal-LM wrapper with `hidden_size=384`, tied weights, valid special IDs, and `auto_map` entries for `AutoConfig`, `AutoModel` and `AutoModelForCausalLM`. Export code, config, tokenizer files and safetensors per revision. The bare backbone must return `last_hidden_state[B,T,384]` for the official classifier. The LM returns raw `logits[B,T,8192]`, supports the usual HF internal label shift when passed ordinary unshifted labels, and accepts 2-D padding masks. The training wrapper computes CE directly against its **already shifted** targets. Make `AutoProcessor.from_pretrained` resolve the fast tokenizer as well. Unit-test a fresh interpreter loading two distinct revisions by name. [Strict evaluator](https://github.com/babylm-org/babylm-eval/tree/6f825c291e2c4c78ad33b1935fd64d45f52642dc/strict)

Use a dedicated evaluator venv. Its requirements pin Transformers 4.51.3, tokenizers 0.21.1 and torch 2.7.0. Keep the appropriate working GPU build of torch installed, resolve the evaluation dependencies around it, run `pip check`, and record deviations from upstream. Check HF reload, causal scoring, one padded classifier update, reading and AoA on the local machine. If a processor or library version requires a loader adaptation, log it and compare predictions with the upstream reference environment on identical test items. Keep the official task data, metrics, prompts and fine-tuning settings.

From the project root, fetch the pinned harness. Run the following from its **strict** directory using the eval venv. The pinned snapshot command below is the revision-locked equivalent of the official `python -m scripts.download_evals`. Authenticate for the EWoK download and accept its dataset terms. Extract the fast EWoK archive using the release's documented password. Verify the AoA JSON exists at the path used by the launcher. [Strict data setup](https://github.com/babylm-org/babylm-eval/blob/6f825c291e2c4c78ad33b1935fd64d45f52642dc/strict/README.md) · [EWoK dataset access](https://huggingface.co/datasets/ewok-core/ewok-core-1.0)

```bash
git clone https://github.com/babylm-org/babylm-eval.git vendor/babylm-eval
git -C vendor/babylm-eval checkout --detach 6f825c291e2c4c78ad33b1935fd64d45f52642dc
cd vendor/babylm-eval/strict
python - <<'PYDATA'
from huggingface_hub import snapshot_download
snapshot_download("BabyLM-community/BabyLM-2026-Strict-Evals", repo_type="dataset",
                  revision="8d52da9424a9ff30b9e8266c4f751aba9c504233", local_dir=".")
PYDATA
python -m nltk.downloader punkt_tab
python -m evaluation_pipeline.ewok.dl_and_filter
unzip -n -P BabyLM2025 evaluation_data/fast_eval/ewok_fast.zip -d .
test -d evaluation_data/fast_eval/ewok_fast
python evaluation_pipeline/global_piqa/dl.py
test -s evaluation_data/full_eval/aoa/cdi_childes.json
# MODEL is one HF-style model ID with 19 real revisions plus main.
bash scripts/eval_zero_shot.sh "$MODEL" causal
bash scripts/eval_zero_shot_fast_all_revisions.sh "$MODEL" causal strict-small
bash scripts/eval_zero_shot_global_piqa.sh "$MODEL" causal strict-small
bash scripts/eval_aoa.sh "$MODEL" causal strict-small
bash scripts/eval_finetuning.sh --model_path "$MODEL" --seed 42
bash scripts/collate_preds.sh "$MODEL" causal strict-small
```

For private local evaluation, have `eval.py` stage the exports in an isolated HF Hub cache under one repo ID, with distinct `refs/chck_<N>M` pointing to content-addressed snapshot directories and `refs/main` pointing to the final snapshot. Or use revision branches on an HF repo if publishing. A local `from_pretrained(directory, revision=...)` can silently reread the same weights. Test two named revisions offline against the hashes and logits of their direct-directory exports. Pre-cache required evaluator assets before switching model loading offline.

The final suite covers BLiMP, its supplement, EWoK, Entity Tracking, COMPS, GlobalPIQA, reading and seven (Super)GLUE fine-tunes. AoA uses the learning trajectory. Run FAST on all 19 named revisions, including the final weights under `chck_100M`. GlobalPIQA has a dedicated runner for both English splits. Export fine-tunes into separate output directories so they cannot overwrite pretrained models. The shell collator already supplies `--fast`. Inspect `results/<model-basename>/all_full_preds_and_fast_scores_causal.json` for missing/null required fields, counts, revision coverage and nonfinite values. Some upstream scripts continue after a failed subcommand. Require per-task completion and successful size checks as well as exit codes. Preserve filtered task versions and official scoring, including subword likelihood and temperature handling. Official held-out scores come from uploading the collated predictions. Label a local subset by its tasks and coverage. The README in `strict/` retains an older leaderboard link. [Pinned scripts](https://github.com/babylm-org/babylm-eval/tree/6f825c291e2c4c78ad33b1935fd64d45f52642dc/strict/scripts) · [2026 leaderboard](https://huggingface.co/spaces/BabyLM-community/BabyLM-Leaderboard-2026)

## 3. Models, exact parameter counts and portable recurrence

### Common decoder and parameter ledger

| Feature | A · full attention | B · merged hybrid | C · two-lane hybrid |
|---|---|---|---|
| Depth, residual width, sequence length | 12, 384, 512 | 12, 384, 512 | 12, 384 **per lane**, 512 |
| Softmax Q/K/V heads | 6 × 64, full causal | 3 × 64, causal within aligned 128-token blocks | Same as B |
| Recurrent heads | — | 6 × 32 key and 32 value dimensions | Same as B |
| SwiGLU intermediate width | 1,152 | 1,152 | 1,152, one evaluation per layer |
| Mixer matrices per layer | 589,824 | 589,824 | 589,824 |
| Delta gates per layer | 0 | 4,620 | 4,620 |
| MLP + two RMS gain vectors per layer | 1,327,104 + 768 | same | same |
| Cross-lane scalars per layer | 0 | 0 | 1 |
| **Trainable per layer** | **1,917,696** | **1,922,316** | **1,922,317** |
| **Total trainable** | **26,158,464** | **26,213,904** | **26,213,916** |

All three include one `8192 × 384` input embedding tied to the output vocabulary projection and one final RMS gain vector of length 384. RoPE has no parameters. Feed-forward weights total `3 × 384 × 1152`. Each 192-wide hybrid branch uses three `384→192` projections and one `192→384` projection, so together they match A's four `384→384` matrices. The delta gates are one `384→12` matrix and 12 biases. These counts were checked by instantiating the three prototype modules and summing their unique trainable tensors. The maximum spread is 0.212%. B and C differ by 12 scalars. Same parameter count does not imply equal runtime.

Use pre-RMSNorm with trainable gain initialized to one, FP32 mean-square and epsilon `1e-5`. Write `N` for a block's mixer norm and `F(u) = Wdown[SiLU(Wgate Nf(u)) ⊙ Wup Nf(u)]` for its pre-norm MLP. All linear projections are bias-free except the delta gates. Dropout and attention dropout are zero. Initialize embedding and linear weights from a zero-mean normal with SD 0.02, overriding mixer output and MLP down projections with SD `0.02/sqrt(24)`. Override the delta-gate weights and biases with zero. Each layer owns its own matrices and norms. In C the same mixer gain serves both lanes and the same MLP update goes to both. For paired B/C seeds, load exactly the same initial values for every common tensor by name. Initialize A's same-shape embeddings, norms and MLPs from the same per-name seeds.

**A.** Start at token embeddings. Compute `u = x + Attn_full(N(x))`, then `x' = u + F(u)`. Rotate all 64 dimensions of Q and K with base-10,000 RoPE, apply SDPA with scale `1/sqrt(64)`, then concatenate heads and output-project. Compute sine/cosine in FP32 before casting. Use the BOS-relative position in the unpadded pack, and apply the same final `RMSNorm → tied LM head` in all models.

**B.** Compute `a = Attn_128(N(x))` and `r = Delta(N(x))` in parallel. Set `u = x + (a+r)/2` and `x' = u + F(u)`. For `Attn_128`, fold the four consecutive 128-token subblocks of a length-512 pack into the batch dimension, then call ordinary causal SDPA. The first token in each subblock sees only itself through that layer's attention branch. RoPE position differences are the same using subblock-relative positions. The delta state carries across **all four** subblocks within the pack. This explicit choice of aligned local attention uses the normal causal SDPA fast path and is straightforward to reproduce.

**C.** Initialize both full-width lanes with the same embedding, `x₀ = z₀ = E[token]`. At each depth compute

```text
u = x + Attn_128(N(x))                 v = z + Delta(N(z))
rho = 0.5 * sigmoid(theta_layer)
xmix = (1 - rho)*u + rho*v             zmix = rho*u + (1 - rho)*v
m = (xmix + zmix)/2                    f = F(m)
x' = xmix + f                          z' = zmix + f
logits = tied_projection(final_RMS((x_last + z_last)/2))
```

Initialize `theta = log(0.05/0.95)`, so `rho=0.025`. Mixing preserves the mean and multiplies the lane difference by `1−2rho = 0.95` initially. The identity residual paths remain strong, and distinct mixer updates break the initial symmetry on the first block. Mixing alone cannot amplify the difference. The first block's post-MLP mean agrees with B at shared weights. Forcing `rho=0.5` **at every layer** makes C reduce to B by induction. This is an inexpensive end-to-end test for scaling, parameter sharing, gradients and readout. Log per-layer `rho`, both lane RMS values, difference RMS divided by mean lane RMS, cosine similarity and both mixer update norms on a fixed dev batch.

### Pared-down Gated DeltaNet

Only the gated delta rule is used here. Short convolutions, output gates, learned timescale vectors and extra head norms are omitted. Each branch computes projected Q, K and V and splits them into six heads. L2-normalize Q and K per token/head in FP32 with denominator `max(norm, 1e-6)`. Use the raw projected V. If the gate projection returns `(b,g)`, take write strength `β = sigmoid(b)` and log retention `ℓ = −softplus(g−4)`. Initially `β=0.5` and retention `exp(ℓ)≈0.982`. For one head, with column vectors and a key-by-value FP32 state, the serial oracle is

```text
S0 = zeros(32,32)
P  = exp(ℓt) * Sprev
et = βt * (vt - P.T @ kt)
St = P + kt @ et.T                    # outer product
yt = St.T @ qt                        # read after writing this token
```

Concatenate all `yt` and apply the `192→384` output matrix. There is no extra query scale in this recurrence. The inherited state decays before prediction, erase and write. A mix-up in that order changes the model. [Gated Delta Networks paper](https://arxiv.org/abs/2412.06464) · [Authors' implementation](https://github.com/NVlabs/GatedDeltaNet)

**Chunk implementation.** The following PyTorch core accepts normalized `q,k`, projected `v` with shape `[batch,heads,time,32]`, and `log_alpha,beta` with shape `[batch,heads,time]`. All matrix work here runs in FP32 with autocast disabled, or FP64 for the oracle tests. Pad time on the right to a multiple of 32 first, using zero Q/K/V, log retention zero and beta zero. Slice output back to valid time. Padding is an identity state transition. For left-padded or variable-length scoring the wrapper can compact each example's valid tokens, bucket by length, right-pad, run this same core, then scatter results back. Apply the same compaction to the aligned attention blocks.

```python
def delta_chunks(q, k, v, log_alpha, beta, state=None, width=32):
    batch, heads, time, dim = q.shape
    chunks = time // width
    tiles = (batch, heads, chunks, width, dim)
    q, k, v = (x.reshape(tiles) for x in (q, k, v))
    prefix = log_alpha.reshape(tiles[:-1]).cumsum(-1)
    decay = prefix.exp().unsqueeze(-1)
    beta = beta.reshape(*tiles[:-1], 1)

    # Retention from just after write j up to the read at i.
    diff = prefix.unsqueeze(-1) - prefix.unsqueeze(-2)
    retention = diff.tril().exp().tril()  # mask before exp as well
    kt = k.transpose(-2, -1)
    lower = (beta * (k @ kt) * retention).tril(-1)
    eye_w = torch.eye(width, device=q.device, dtype=q.dtype)
    rhs = torch.cat((beta * v, beta * decay * k), dim=-1)
    factors = torch.linalg.solve_triangular(
        lower + eye_w, rhs, upper=False, unitriangular=True
    )
    u, w = factors.split(dim, dim=-1)

    # For incoming state S, innovations are u - w @ S.
    reads = (q @ kt) * retention
    local_y = reads @ u
    read_carry = decay * q - reads @ w
    last_keys = (k * retention[..., -1, :].unsqueeze(-1)).transpose(-2, -1)
    eye_d = torch.eye(dim, device=q.device, dtype=q.dtype)
    transition = decay[..., -1:, :] * eye_d - last_keys @ w
    write = last_keys @ u

    if state is None:
        state = torch.zeros_like(write[:, :, 0])
    incoming = []
    for i in range(chunks):
        incoming.append(state)
        state = transition[:, :, i] @ state + write[:, :, i]
    y = local_y + read_carry @ torch.stack(incoming, dim=2)
    return y.reshape(batch, heads, time, dim), state
```

The unit-lower solve removes earlier writes from each token's prediction error. It and all quadratic tile products are batched over examples, heads **and chunks**. Only the 16 inter-chunk state transitions at length 512 are sequential. Use regular autograd, retain the graph through the carry and avoid in-place state mutation. Keep FP32 decay/state even under BF16 training. The serial oracle also works on partial chunks and supplies a slow diagnostic fallback if a vendor triangular solve fails. A portable faster fallback for a unit-lower system `(I+L)X=B` sets `P=−L, X=B`, then repeats `X=X+P@X, P=P@P` five times for width 32. The 32nd matrix power of the initial strictly lower triangular `P` is zero in exact arithmetic. Validate it with the same tests. [PyTorch triangular solve](https://docs.pytorch.org/docs/2.11/generated/torch.linalg.solve_triangular.html)

One prototype fixture (two batches, two heads, 96 tokens, dimension 7, three chunks) checked output, final state and gradients through Q, K, V and both gate inputs against a serial FP64 oracle. CPU FP64 maximum absolute error across these comparisons was **1.1e−14**. The local GPU's FP32 implementation was within **3.9e−6**. A second check on the GRE exercised the code above against serial FP32 with nonzero incoming state and right padding at lengths 1, 31, 32, 33, 129, 511 and 512. Both valid outputs and final states passed the FP32 tolerances in §4. Across HIP and CUDA, agreement means the same algebra and explicit tolerance tests. Different reduction orders prevent a general bitwise guarantee. [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)

## 4. Two-stage execution and spending decision

### Stage 1 · local GRE, $0 cloud spend

**Training recipe.** Use FP32 parameters, RMS reductions, optimizer moments, residual additions and CE reduction. Autocast dense linear layers and SDPA to BF16. Use AdamW with betas (0.9, 0.95), epsilon 1e−8, weight decay 0.10 on matrices (including the tied embedding once), zero decay on norms, biases and the cross-lane scalar. Clip global grad norm to 1.0 after accumulation. Start at peak LR 3e−4, warm up linearly from zero over 2M training words, then cosine-decay to 10% of peak at 100M words. Compute the LR for the update ending at the current word count. Use 32 packs/update, initially 8 packs × 4 microsteps, up to 16,384 valid targets/update. Divide accumulated **summed** CE by the real valid-target count across that optimizer update. This also handles partial packs and shortened milestone updates. Expect roughly 10.2k optimizer updates in ten epochs, plus packing/milestone slack.

Give A a real tuning allowance. On development seed 11, run each model at peak LR 3e−4 and 6e−4 through 10M words using the full run's schedule. Select A's LR by dev NLL. Select one common B/C LR by mean B/C dev NLL, with the lower LR winning ties. Publish all six scores and freeze the rest of the recipe. Restart the pilot from scratch with seed 17. The data order changes by seed and matches within each triplet. Keep effective batch, optimizer schedule, tokenizer and validation points identical across devices and models.

**Local build order**

1. **Correctness.** Check unique parameter counts, embedding weight aliasing, shared norm/MLP identities and the forced-merge C=B test. Compare full causal SDPA to an explicit masked softmax on tiny tensors, and 128-block SDPA to a dense block mask around positions 127–129. Perturb only a future suffix and compare all prefix logits and gradients of a prefix loss with respect to prefix/suffix *input embeddings*. Suffix gradients must be zero. Alter a preceding pack, then confirm that outputs in the next pack stay fixed. Verify left/right padding, source boundaries, short tails, EOS loss, single-token scoring and the exporter's label shift.
2. **Recurrence.** Save seeded CPU inputs and upstream random output/final-state gradients. Test one and multiple heads, zero and nonzero incoming state, lengths 1, 31, 32, 33, 127, 128, 129, 511 and 512, and at least one 1,024-token stress sequence. Compare serial, chunk and concatenated split-call outputs, carry and gradients of inputs, incoming state and projection/gate weights. Run FP64 CPU gradcheck on a tiny case. Include beta near 0/1, retention near 0/1, duplicate keys and very small Q/K. Set `allclose(atol=1e-9, rtol=1e-8)` for ordinary FP64 and `atol=2e-5, rtol=2e-4` for FP32 on unit-scale fixtures. Check near-zero gradients by absolute error. Evaluate separately any ill-conditioned normalization case against the same FP64 inputs. For a BF16-path comparison use relative L2 error ≤0.02 for outputs and ≤0.05 for gradients on nondegenerate fixtures, with a 1e−5 norm floor. Require finite results. Persist maximum errors and exact modes.
3. **Training smoke.** Overfit 32 tiny packs of actual text with each arm for up to 300 updates, seeking at least a 50% drop in training NLL. Verify gradients reach the delta gates and the lane scalar over successive steps. Compare an uninterrupted run with stop/resume at step 10 through step 20. Reload an intermediate export and reproduce its summed log likelihood on held-out strings. Exercise one official fast task, one classifier update and a two-revision AoA loader check before a long run.
4. **Sustained timing.** On real mmap packs sweep microbatch 4, 8, 16 with accumulation 8, 4, 2. Measure each arm for ≥20 warmup and ≥100 timed **optimizer** updates, including input transfers, CE, backward, clipping and update. Synchronize at timing boundaries and count only valid targets. Record targets/s, words/s, median and p95 update time, active backend, peak allocated/reserved/whole-device memory and temperatures. Repeat the winning shape for 10 minutes with validation and one actual export. Keep ≥2 GiB free for the desktop. Use the measured end-to-end rate in the budget sheet.
5. **Full Strict-Small pilot.** Run all of A17, B17 and C17 through ten complete passes, 100M words each. Measure fixed-dev NLL every 1M words (a weights-only export is sufficient at the 19 official milestones). Keep the same partial-batch boundaries for all arms. Freeze the target loss and spending gate below before viewing the B/C curves. Score the locked final checkpoints on BLiMP and Entity Tracking as the first transfer readout, report EWoK and remaining official tasks as resources allow. Run the final full dev check on all three. Store the 19 revisions regardless of the spending outcome.

**Wall-clock estimate grounded in the actual GRE.** A temporary 12-layer prototype used PyTorch `2.11.0+rocm7.2`, eager BF16, FP32 delta solves, FP32 weights, causal SDPA, 8 × 512 × 4 accumulation, gradient clipping and AdamW. Each arm ran 5 warmup and 20 synchronized timed optimizer updates on fresh random IDs generated on device (327,680 timed targets per arm). These are measured training-step rates. The production estimates assume 50–80% of those rates on real packs and add 15% for periodic dev checks and saves. Replace both assumptions with the sustained test in step 4.

| Arm | Measured targets/s | Peak allocated / reserved GiB | Compute alone at 100M–130M targets | Compute alone at actual 166.62M | Planned wall time at actual count |
|---|---:|---:|---:|---:|---:|
| A | 77,623 | 1.99 / 2.14 | 0.36–0.47 h | 0.60 h | **0.86–1.37 h** |
| B | 42,821 | 2.82 / 3.01 | 0.65–0.84 h | 1.08 h | **1.55–2.49 h** |
| C | 39,397 | 3.02 / 3.13 | 0.71–0.92 h | 1.17 h | **1.69–2.70 h** |

Compute hours are `valid_targets / (targets_per_second × 3600)`. For example, if C sustains only 10k valid targets/s, allow 4.63 training hours before measured evaluation/checkpoint time. Report actual end-to-end elapsed time and GPU-hours alongside sample efficiency. The short prototype used generated batches, omitted official evaluations and never trained on the BabyLM corpus. Its loss provides no quality signal.

### The $0 → paid gate

Pre-register **words to a fixed dev NLL** as primary. Set the target to A17's NLL at **60M** words, without access to B/C results, then publish that numerical target in `pilot.json` and reuse it across confirmation seeds. At fixed 1M-word validation points, use the first downward crossing followed by a second point at or below target, with linear interpolation of the bracketing measurements. Mark a run that never confirms a crossing as censored at 100M. Also report the final full-dev NLL, per-source NLL and exposure curves. Display B−A and C−A alongside C−B.

**Authorize an H100 trial only if all three conditions hold.**

- All local correctness, resume and evaluator smoke checks pass. The complete local triplet reaches the matched word budget without divergence. The actual loader throughput, VRAM and checkpoint storage fit.
- In the pilot both B and C reach the registered target. C uses **at least 5% fewer words than B** and C's final full-dev NLL is **at least 0.01 nat/target lower than B**. As a competitiveness check, C finishes within 0.02 nat/target of A or better. These are engineering thresholds selected before confirmation. A selected, single-seed win warrants replication.
- The budget sheet reserves evaluation and storage, and there is a concrete reason to rent, such as shortening a queue of paired runs or confirming portability. If local capacity already suffices, run the confirmations locally and spend $0.

Failure of the signal gate ends paid escalation. If only Entity Tracking improves, report that separately as an exploratory task result. If a software/parity bug invalidated the pilot, fix it and rerun affected matched arms locally before applying the gate again.

### Stage 2 · H100 PCIe, hard ceiling $100 all-in

Runpod lists the H100 PCIe at **$2.89/h Secure Cloud**. At that price $100 covers 34.60 GPU-hours before storage and other charges. Use the live all-in quote at launch. Default allocation below totals exactly $100. Reserve **0.5 h** for parity and timing, **24 h** for confirmation training and **7.5 h** for evaluation/overrun, leaving **$7.52** for non-GPU charges. The 32 h GPU envelope costs $92.48. Persist a running ledger and terminate the pod when its next job plus checkpoint/transfer margin no longer fits. Copy exports/results back and release chargeable volumes when their contents are verified. [Runpod H100 PCIe pricing](https://www.runpod.io/gpu-models/h100-pcie)

1. In the first half-hour, replay local golden fixtures on CUDA, compare single-step loss/gradients against ROCm, and bench actual A/B/C shapes including warmup. Fail parity or fail the spending forecast → terminate and continue locally. Disable TF32 for FP32 reference tests. Use the portable path for the main cross-hardware comparison.
2. Run complete paired triplets on fresh seeds **101, 202, 303**. Add **404 and 505**, in that order, only if whole triplets and reserved evaluations fit. Match schedules, effective batch and seed-specific data across all arms. For each estimate `H_triplet = 1.2 × (166617170 / 3600) × (1/rA + 1/rB + 1/rC)`, with measured training rates and a provisional 20% allowance for I/O and dev. If using end-to-end rates that already include these, remove the 1.2. For illustration, H100 rates of 60k/24k/20k would imply 6.02 h/triplet and **$52.17 for three**, with the reserve intact. H100 rates here are hypothetical. Run further whole pairs/triplets on the GRE if the paid allowance runs out. Keep hardware balanced within a seed and label it in the results.
3. Evaluate final BLiMP and Entity Tracking for every seed and arm. Also report them at the nearest saved checkpoint to the fixed loss, disclosing actual loss and exposure gaps. Run the complete official suite, including final fine-tunes and intermediate FAST/AoA, first on the **preselected seed 101 triplet** (use seed 17 if there is no confirmation). Estimate its cost from a complete small task, a timed slice of MNLI/QQP and FAST/AoA examples × revisions. Move the remaining evaluations to the free GPU if they would exceed the reserve. Prioritize comparable coverage across A/B/C. Record per-task metric, seed, split, coverage and local versus leaderboard scoring. Report every paired seed delta, mean and range, including censored outcomes. Keep the selected pilot out of confirmation averages. Three seeds warrant an effect estimate with visible variability.
4. After confirmation, a cheap **lane ablation** on frozen C checkpoints measures dev NLL and Entity Tracking when the two post-block lanes are replaced by their mean after exactly one selected layer (1, 4, 8 or 11). This preserves that layer's readout mean and removes its lane difference for the next layer. Use B as a null control and C with no intervention as the paired reference. A retraining ablation can enable learned exchange only every fourth block, with identity mixing elsewhere, while retaining the shared MLP at every block. Run matched seeds only after funding the main comparison. Report intervention sensitivity separately from evidence of learned linguistic specialization.
5. **Strict 100M is an alternative follow-up.** Use the [official 100M training release](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict/tree/9e57baaaa91ac3c638746be14d1d5fa6c789f4cf), retain the 10M-trained tokenizer for a controlled scaling test, recount all IDs and words, and label the new track and exposure. A one-pass 100M-word B/C run from scratch is a concrete test of more unique text at the same exposure. Ten passes approach **1B word exposures**, roughly ten times the Strict-Small training cost per arm at comparable fertility. For full Strict evaluation include the additional 200M through 1,000M revisions reached. For shorter runs configure the harness revision list to the actual endpoint. Recalculate from measured rates and choose scaling only if that paired comparison fits. [Strict/Strict-Small rules](https://babylm.github.io/guidelines.html)

## 5. Failure modes that can change the result

| Failure mode | Implementation or diagnostic |
|---|---|
| Wrong GPU or runtime | `rocminfo` here shows both the discrete `gfx1100` and an integrated `gfx1036`. Select the GRE, inspect its PCI ID, architecture, free memory, `torch.version.hip` and `torch.cuda.get_device_properties`. Use PyTorch's `"cuda"` device API on ROCm. Leave `HSA_OVERRIDE_GFX_VERSION` unset on a native `gfx1100` build. If kernels are missing, select an AMD-supported Radeon driver/wheel/container combination with native support. The Ryzen 7 7700 reports **8 physical cores / 16 logical CPUs**. Start a memory-mapped loader at 2 workers. |
| Backend-dependent speed or precision | Start eager, log SDPA dispatch from a profiler, and test `sdpa_kernel(SDPBackend.MATH)` as the reference. Use `is_causal=True, dropout_p=0` for unpadded training. In an explicit combined mask path pass `is_causal=False` and use boolean `True` for permitted pairs. Bucket lengths/compact pads or handle all-masked pad queries explicitly. Test BF16 forward **and backward** on the installed stack. If only FP16 is viable, use dynamic loss scaling, unscale before clipping and rerun the gate. Treat `torch.compile` as an optional fixed-shape timing experiment after eager tests, including compile cost and memory. |
| Position or state leaks | Re-index RoPE and aligned attention blocks from the first valid position, including with left padding in the official fine-tuning runner. Zero state on every new pack/example, preserve state across delta chunks and 128-token attention blocks. For eval examples longer than 512, allow a dynamic longer forward with consecutive local blocks and a continuous delta state. Extend RoPE tables dynamically and report length distribution and any official task truncation. This gives every arm the evaluator's same input without changing training length. |
| Silent instability or lane collapse | Compute prefix decays and norm reductions in FP32. Take decay differences in log space, mask upper-triangular entries before exponentiating, monitor retention/write saturation, state and update RMS, lane-difference RMS and nonfinite gradients by layer. For parity failures first disable autocast/TF32 and compare the first failing token, chunk boundary and gate derivatives to the oracle. |
| Optional kernels quietly change the experiment | Keep the pure PyTorch core the default on both devices. If testing `fla.ops.gated_delta_rule`, adapt the operator to these conventions. Use normalized Q/K, query scale 1, natural-log decay, correct state orientation, beta convention and read-after-write order. Disable any duplicate normalization, convolution or output gate. Pin the commit, verify outputs, final state, input/parameter gradients and a short training trajectory before accepting an acceleration. Re-time B **and** C on that path. |
| Misleading eval or incomplete accounting | Test multi-piece words and BOS handling by hand against summed next-token log probabilities. Check the evaluator's own completion masks and length normalization. Freeze downstream settings, keep supervised task fine-tuning independent per task, and retain final and FAST predictions separately. Record model selection, failed runs, blocked tasks, measured cost and paid storage. Each FP32 weights-only snapshot is about 100 MiB. The 19 revisions consume about 1.86 GiB per arm/seed before de-duplication. Budget disk separately for optimizer recovery, fine-tunes and exports, especially across seeds. |

AMD lists the GRE as a supported RDNA3 target in its Linux matrix. PyTorch documents the shared CUDA/HIP device API, selectable SDPA kernels and backend-dependent numerical differences. Consult the matrix for the exact host or container versions used in the sustained pilot. [AMD Radeon support](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.1.1/reference/system-requirements.html) · [PyTorch HIP semantics](https://docs.pytorch.org/docs/stable/notes/hip.html) · [SDPA reference](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) · [Optional FLA implementation](https://github.com/fla-org/flash-linear-attention)

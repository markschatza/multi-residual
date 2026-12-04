**Go with BabyLM Strict-Small for residual routing. No-go for KV-cache compaction.** On $100, the credible question is whether two persistent residual lanes reach a given held-out loss after fewer training words, and whether that advantage transfers to an external task. I would bet on a modest loss improvement before I would bet on better grammar, world knowledge, or language understanding.

### 1. What BabyLM can tell you

The 10M- and 100M-word limits measure corpus size. They say little about how far back a model must look. BabyLM includes short utterances as well as longer material, but packing utterances into a long training sequence does not create long-range dependencies. BLiMP scores sentence-level grammatical contrasts. EWoK tests world knowledge in short contexts. Entity Tracking is the closest fit for a recurrent lane because it requires retaining and updating state across sentences. None of these scores tells you how retrieval degrades when a fixed-size cache starts evicting information. A model can win Entity Tracking without demonstrating useful long-context compaction. [Challenge guidelines](https://babylm.github.io/guidelines.html) · [Official evaluation suite](https://github.com/babylm-org/babylm-eval)

**The evidence for sample efficiency is stronger for depth routing than for local/recurrent specialization.** A 2026 BabyLM study found that AttnRes reached the same development loss after fewer training words and lowered test loss across three paired seeds at both corpus sizes. Its BLiMP advantage disappeared when models were compared at equal development loss. That is direct evidence for faster learning and weak evidence for a distinct linguistic benefit. Two persistent lanes are a different mechanism, so reproducing even the loss result would be meaningful. [Wang, 2026](https://aclanthology.org/2026.babylm-main.68/)

For recurrent mixing, a separate 432-run BabyLM study found that autoregressive Transformers led its public evaluations at every tested scale. Gated DeltaNet improved Entity Tracking while losing ground on grammar and broader transfer. My prior for your hybrid is therefore a possible tracking gain and uncertain BLiMP, EWoK, and SuperGLUE gains. There is little basis for predicting it will beat a well-tuned Transformer with a strong curriculum or distillation recipe. Those comparisons would require their own controls. [Laitenberger et al., 2026](https://aclanthology.org/2026.babylm-main.7/)

### 2. The strongest experiment under $100

Run **Strict-Small only**, with three small causal decoders:

| Model | Design |
|---|---|
| A | Tuned single-stream Transformer with full attention |
| B | Single residual stream with local and recurrent updates merged at each block |
| C | The same mixers as B, with their outputs carried in separate lanes and a learned cross-lane mix |

**C versus B is the decisive comparison.** It isolates the value of preserving separate states across depth. A tells you whether the entire design earns its added complexity. Match tokenizer, data order, token exposures, context window, parameter count, and tuning allowance. Record actual throughput and GPU-hours because recurrent kernels can change the cost substantially.

Predeclare **training words seen to reach a fixed development loss** as primary. Count repeated exposures. Report BLiMP and Entity Tracking at equal exposure and, where learning curves overlap, equal loss. Report EWoK and the SuperGLUE fine-tuning results separately. Start around 20–30M parameters, time all three models and the evaluation pipeline, and size the runs for three paired seeds. Reserve $25 for evaluation and overruns. The pilot determines affordability.

### 3. Benchmark choice

A short-context `autoresearch`/NanoGPT speedrun is better for rapid iteration on loss per GPU-minute. Faster kernels can win by processing more tokens, so that result alone cannot establish sample efficiency. PG-19 plus distance-controlled retrieval is the right shootout for compaction: sweep context length and cache bytes, then report book-text loss, retrieval accuracy, and decode latency against full-cache attention. [autoresearch](https://github.com/karpathy/autoresearch) · [PG-19](https://github.com/google-deepmind/pg19)

**Spend the $100 on the three-way Strict-Small experiment.** It gives you a published external benchmark, a directly relevant prior result, and an interpretable outcome even if the two-lane model only learns faster or only improves Entity Tracking.
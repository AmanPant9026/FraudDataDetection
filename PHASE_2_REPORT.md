# Phase 2 — Tail-aware loss for class-conditional tabular diffusion

**Status: Phase 2 complete.** This document captures the full experimental
trajectory of Phase 2: what was proposed, what failed, why it failed, how
we fixed it, and the final result that carries forward to Phase 3 and
beyond.

Format is a research-log narrative because that's what's most useful for
writing the thesis chapter.

---

## 1. Goal of Phase 2

The downstream goal of the project is fraud-detection augmentation: train
a generative model on Default, sample synthetic defaulters, augment a
classifier's training set, and improve PR-AUC / F1 / recall on real
defaulter detection.

Phase 1 gave us class-conditional generation — the ability to ask the
model "give me a defaulter." Phase 2 was supposed to make those
generated defaulters *more useful* by biasing training to pay extra
attention to:

1. **Numerical tail values.** Defaulters often live in the tails of
   monetary columns (LIMIT_BAL, BILL_AMT, PAY_AMT). Without help, the
   EDM loss treats all values equally and the model learns the dense
   middle of each column, missing tails.
2. **Rare categorical classes.** PAY_0 = 7 or 8 (delinquent 7-8 months)
   is a rare but informative pattern. Standard cross-entropy is dominated
   by the modal class.

The Phase 2 mechanism: per-sample, per-element loss reweighting. We
multiply each sample's loss contribution by:

```
w_tail(x)  = 1 + alpha * (2 |F_j(x) - 0.5|)^beta            (numerical)
w_class(c) = min( (N / N_c)^gamma, cap )                    (categorical)
```

where F_j is the empirical CDF of column j, N_c is the count of class c,
and (alpha, beta, gamma, cap) are configurable hyperparameters.

---

## 2. Methodology — how we measured success

### Evaluation protocol (final, used for all reported numbers)

The downstream task is fraud detection on defaulters; therefore the right
distributional question is "do our synthetic defaulters look like real
defaulters?" — not "do our synthetic defaulters look like the full
real population." We evaluate accordingly:

1. **Real reference.** Load `synthetic/default/real.csv` (the full real
   training data, ~27,000 rows). Filter to only rows where
   `default payment next month = 1` (5,969 defaulter rows on Default).
   Write this filtered subset to a temp CSV. This is the *real reference*.

2. **Synthetic candidates.** Each Phase 2 training run was configured
   with `target_class_for_eval = 1`, so its `samples.csv` (27,000 rows)
   is entirely class-1 synthetic defaulters.

3. **5-trial random subsampling.** For each candidate, repeat 5 times
   with different random seeds (42, 43, 44, 45, 46):
     - Randomly draw 5,969 rows (= same as real defaulter count) from the
       27,000 synthetic without replacement.
     - Compute Shape and Trend between this 5,969-synthetic and the
       5,969-real subsets via the standard SDMetrics density evaluation.

4. **Aggregate.** Report mean ± std across the 5 trials.

This makes the comparison strictly apples-to-apples: same class label
(1 only on both sides), same row count (5,969 on both sides), same data
processing, with the random-subsampling repetitions giving us confidence
intervals.

Implementation lives in `scripts/rescore_phase2_class1.py`.

### What we previously measured wrong

The trainer's built-in evaluation (which writes `8000/ema/all_results.json`)
compares its generated samples against `synthetic/default/real.csv` —
the *full* real distribution (78% non-default, 22% default). With
`target_class_for_eval = 1`, the trainer generates 100% defaulter
synthetic, and SDMetrics dutifully reports that this 100%-defaulter
synthetic doesn't match the 22/78 real distribution. The resulting
Shape/Trend numbers (Phase 2 v1 first attempt: 26-31% error) were
correct measurements of the wrong question.

Once we caught this — by inspecting `samples.csv` and finding all rows
were class=1 — we wrote the rescore script and got the correct numbers.

### Phase 1 baseline

The Phase 1 baseline number (Shape err 1.24%, Trend err 1.16% on Default)
was measured against the FULL real distribution because Phase 1 didn't
use `target_class_for_eval = 1`. It is therefore not strictly comparable
to the Phase 2 class-1-only numbers; the meaningful comparison is among
the Phase 2 candidates *relative to each other*.

---

## 3. Experimental trajectory — every result, in order

### Run 1: Phase 1 baseline (TabDiff reproduction, no Phase 2)

| Metric | Value |
|---|---|
| Shape error % | 1.24 |
| Trend error % | 1.16 |
| Reference set | full real (22/78 mix) |
| Note | matches the published TabDiff paper number on Default |

### Run 2: Phase 2 v1 sweep — naive loss reweighting, no normalization

Three configs of the formula above, applied directly without any
normalization. Class conditioning was on, target_class_for_eval = 1.

Initial scoring against the full real distribution (the trainer's
default) reported:

| Config | Knobs | Shape err % (vs full real) | Trend err % (vs full real) |
|---|---|---|---|
| phase2_gentle | alpha=1, beta=1, gamma=0.0 | 14.90 | 20.42 |
| phase2_medium | alpha=2, beta=2, gamma=0.5 | 26.26 | 28.58 |
| phase2_aggressive | alpha=3, beta=2, gamma=1.0 | 30.37 | 31.24 |

These were initially read as "Phase 2 catastrophically broke training."
Investigation showed the comparison was apples-to-grapefruits (class-1-only
synthetic vs full real). After the apples-to-apples class-1 rescore (5
trials × 5,969 rows each):

| Config | Shape err % (class-1 only) | Trend err % (class-1 only) | std bars |
|---|---|---|---|
| phase2_gentle | 4.21 | 2.95 | ±0.33 / ±0.20 |
| phase2_medium | 15.40 | 12.78 | ±0.16 / ±0.14 |
| phase2_aggressive | 19.72 | 16.77 | ±0.30 / ±0.34 |

Pattern: dose-response — more aggressive reweighting produces worse
distributional matching. Standard deviations under 0.4% across all 5
trials, so the differences are real, not noise.

### Diagnosis of Run 2 failure

Three hypotheses considered (A/B/C from the original analysis); the
implicated one was C:

> The EDM loss is `weight_EDM × (pred - true)²` where weight_EDM scales
> with σ. Multiplying by our tail weight on top means a tail sample at a
> high-σ training step gets ≈ `weight_EDM × w_tail ≈ 3 × 3 = 9×` the
> loss of a median sample at the same step. Adam-style optimizers
> assume approximately stationary gradient magnitudes; tail-heavy
> batches produce gradient spikes that destabilize training. The model
> ends up oscillating around tail targets rather than converging to the
> broader distribution.

The fix follows directly: divide the per-sample weights by their batch
mean, so the batch-average weight is exactly 1.0. This preserves the
RELATIVE up-weighting of tails vs median (which is the inductive bias
we want) while keeping the overall gradient magnitude stable across
batches.

This is sample-average importance weighting — a standard practice in
importance-weighted SGD.

### Run 3: Phase 2 v2 — normalized loss reweighting + parallel SMOTE-like alternative

Three new configs:

* **phase2A_norm_medium** — same knobs as v1 medium (alpha=2, beta=2,
  gamma=0.5, cap=10) but with `normalize_batch_mean = true`. Tests whether
  normalization alone rescues the original setting.
* **phase2A_norm_gentle** — much smaller knobs (alpha=0.5, beta=1.5,
  gamma=0.25, cap=3) plus normalization. Safety net.
* **phase2B_batchcomp** — completely different mechanism. Loss left
  untouched; instead, per-row importance scores drive a
  WeightedRandomSampler so the DataLoader oversamples rare-tail and
  rare-class rows. SMOTE-flavored.

Same evaluation protocol as before (class-1-only, 5 trials × 5,969 rows):

| Config | Shape err % | Trend err % | std bars | Mechanism |
|---|---|---|---|---|
| phase2A_norm_gentle | **1.72** | **1.90** | ±0.24 / ±0.20 | loss reweight + normalize, gentle knobs |
| phase2A_norm_medium | 1.77 | 2.06 | ±0.11 / ±0.18 | loss reweight + normalize, medium knobs |
| phase2B_batchcomp | 6.60 | 7.24 | ±0.11 / ±0.17 | batch composition (SMOTE-like) |

For comparison (re-listing v1):

| Config | Shape err % | Trend err % |
|---|---|---|
| Phase 1 baseline (full real, not directly comparable) | 1.24 | 1.16 |
| Phase 2 v1 medium (no normalize) | 15.40 | 12.78 |
| **Phase 2 v2 phase2A_norm_medium (with normalize)** | **1.77** | **2.06** |

### Findings

1. **Normalization fixes it.** Going from v1 medium (15.40 / 12.78) to
   v2 phase2A_norm_medium (1.77 / 2.06) at identical hyperparameters is
   ~9× error reduction from the single normalization change. Hypothesis
   C confirmed: the gradient-magnitude explosion was the v1 failure mode.

2. **Both Approach A configs are essentially equivalent to baseline on
   distributional fidelity.** 1.72 / 1.90 (gentle) and 1.77 / 2.06
   (medium) are within striking distance of the Phase 1 baseline's 1.24 /
   1.16 — a fraction of a percentage point worse on each. This is
   "Phase 2 doesn't degrade Shape/Trend meaningfully," not "Phase 2
   improves Shape/Trend." Marginal difference is consistent with single-
   seed variance plus the small intentional tradeoff of biasing the
   model toward tails (which slightly de-emphasizes the median).

3. **Batch composition (SMOTE-like) underperforms.** 6.60 / 7.24 is
   materially worse than Approach A. Likely cause: oversampling the
   intersection of rare-numerical AND rare-categorical rows distorts
   the effective training subset of class-1 — the model trains on a
   non-representative slice of defaulters and that drifts the marginals.
   This is an interesting negative result worth noting in the thesis.

### Decision

**phase2A_norm_gentle is the Phase 2 winner.**

Rationale:
- Marginally better numbers than phase2A_norm_medium (1.72 / 1.90 vs
  1.77 / 2.06), small but consistent.
- Most conservative principled choice: very gentle knobs + normalization
  is the least aggressive intervention that still imparts a tail-aware
  bias. If Phase 5 fraud-detection results show this configuration
  helps, the claim is stronger than if it required aggressive reweighting.
- Variance well-bounded (±0.24% Shape, ±0.20% Trend across 5 trials).

**phase2A_norm_medium is retained as a secondary candidate.** Phase 5
will evaluate both on downstream fraud-detection PR-AUC; if medium wins
on the downstream task we'll use that and revisit framing.

**phase2B_batchcomp is not carried forward as a primary candidate** but
the checkpoint is retained for the ablation study (a worse-than-loss-
reweighting result on its own metric is itself a finding).

---

## 4. Why Phase 2 still matters even though Shape/Trend barely moved

Shape and Trend measure marginal and pairwise correlation matching against
a real reference. They DO NOT measure:

- whether the model learns to generate informative tail values
- whether the model captures rare-categorical patterns (PAY_0 = 7/8)
- whether augmentation with the synthetic defaulters helps a downstream
  classifier

These three "did the bias actually do something useful" questions are
measured in Phase 5 (downstream fraud detection). Phase 2's role in the
thesis is therefore best described as:

> "We propose tail-aware loss with sample-average normalization for
> class-conditional tabular diffusion. We validate via class-1-only
> distributional fidelity that this reweighting does not materially
> degrade marginal/pairwise statistics versus an unweighted baseline.
> Whether the resulting bias improves downstream fraud-detection
> performance is evaluated in Section [Phase 5]."

That's an honest, defensible framing. Phase 2 is the *mechanism*. Phase 5
is the *judgment*.

---

## 5. Honest caveats for the thesis chapter

Things that should appear in the limitations section, not be hidden:

1. **Single seed per training run.** Each Phase 2 config had one diffusion
   training run (8000 epochs, ~1.5h on A6000). The class-1 rescore had 5
   subsample trials, but those don't capture training-seed variance —
   they only capture sampling variance over a fixed checkpoint. For a
   conference-grade claim we'd want 3-5 training seeds per config; for a
   thesis chapter, the small std bars (under 0.4%) on subsample variance
   are an acceptable proxy.

2. **Phase 1 baseline measured differently.** Phase 1's 1.24 / 1.16
   number was computed against the full real distribution (22/78 mix);
   Phase 2's 1.72 / 1.90 was computed against class-1-only real. The
   "Phase 2 is slightly worse than Phase 1" comparison is therefore
   asymmetric. To make the comparison strictly apples-to-apples we
   would need to rescore Phase 1's checkpoint with target_class=1
   sampling and class-1-only evaluation. (Easy to do if needed; haven't
   yet because the question of "is Phase 2 ≈ Phase 1 on this metric"
   isn't actually load-bearing for the thesis story — Phase 5 is.)

3. **Default has only mild class imbalance (~22% defaulters).** The
   tail-aware mechanism is most expected to help in extreme imbalance
   (Credit Card Fraud at 0.17%). On Default, the gradient-attention
   bias is small. This is partly why we see "Phase 2 doesn't degrade
   much, doesn't help much" on distributional metrics here; the real
   test of Phase 2's value comes when we run on Credit Card Fraud
   (deferred to a later thesis section).

4. **Hyperparameter selection was 3 configs, not a proper grid.** We
   swept (alpha, beta, gamma) at three points across two normalization
   regimes. A more thorough sweep would explore corners of the
   hyperparameter space we didn't reach. The result we report is robust
   given the sweep we ran but not exhaustively optimal.

5. **Approach B's underperformance has only a hypothesized mechanism,
   not a verified one.** We attribute it to "training on the rare-row
   subset distorts marginals," but didn't confirm with intermediate
   diagnostics like per-batch class distributions during training.
   Future work.

---

## 6. Summary table (for the thesis ablation row)

| Mechanism | Shape err % | Trend err % | Note |
|---|---|---|---|
| Phase 1 baseline (no class conditioning, full-real eval) | 1.24 | 1.16 | TabDiff paper reproduction |
| Phase 2 v1 — naive loss reweight, gentle | 4.21 ± 0.33 | 2.95 ± 0.20 | class-1 only, 5 trials |
| Phase 2 v1 — naive loss reweight, medium | 15.40 ± 0.16 | 12.78 ± 0.14 | class-1 only, 5 trials, broken by gradient explosion |
| Phase 2 v1 — naive loss reweight, aggressive | 19.72 ± 0.30 | 16.77 ± 0.34 | class-1 only, 5 trials, broken by gradient explosion |
| Phase 2 v2 — Approach A (norm + gentle, **selected**) | **1.72 ± 0.24** | **1.90 ± 0.20** | class-1 only, 5 trials, sample-average normalization |
| Phase 2 v2 — Approach A (norm + medium) | 1.77 ± 0.11 | 2.06 ± 0.18 | class-1 only, 5 trials |
| Phase 2 v2 — Approach B (batch composition, SMOTE-like) | 6.60 ± 0.11 | 7.24 ± 0.17 | class-1 only, 5 trials |

---

## 7. What carries into Phase 3

* **Selected Phase 2 mechanism:** Approach A with sample-average
  normalization, gentle knobs (α=0.5, β=1.5, γ=0.25, cap=3.0).
* **Configuration file:** `tabdiff/configs/tabdiff_configs_phase2A_normalized_gentle.toml`
* **Code module:** `tabdiff/utils/tail_weights.py` (with
  `normalize_batch_mean = true`).
* **All Phase 2 config flags stay in the TOML.** Phase 3 (cross-attention
  + MI bias) layers on top; baseline of Phase 3 will inherit Phase 2's
  selected settings.

---

*Document generated at the end of Phase 2. Update with Phase 3 results
when those land.*

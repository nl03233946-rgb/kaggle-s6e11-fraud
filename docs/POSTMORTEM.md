# Postmortem

A retrospective on Kaggle Playground S6E11 — Predicting Credit Card Fraud.

**Final: public 0.95306 · private 0.94877 · rank 642 / 3768 (top 17%).**

This is not a story about finding a magic feature. It is a story about a long,
incremental search, a late negative result, and a gate that prevented the final
submission from getting worse.

---

## 1. Starting point

The competition data is a synthetic tabular fraud dataset:

- 699,960 train rows, 299,984 test rows;
- 26 columns including `id` and binary `is_fraud`;
- 1.67% positive rate;
- ROC-AUC metric.

The early notebooks established a conventional pipeline: EDA, feature
engineering, LightGBM/XGBoost/CatBoost benchmarks, then a small ensemble. The
first solid single-model LightGBM was around **0.9461** validation AUC. That was
the honest starting point.

The important early decision was to fix one split immediately:

```python
StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

Every later model used that split. Without it, the V3–V13 comparisons would have
been noise.

---

## 2. Timeline

### Phase A — base models (V1–V2, notebooks 01–11)

- EDA and risk framing.
- LightGBM / XGBoost / CatBoost / GLM benchmarks.
- Digit features, per-value target encoding, count encoding, interactions.
- Seed bagging.
- Advanced recipe with GLM-offset boosting.
- Max-score and max-score-v2 experiments.

The best self-trained members reached roughly **0.950–0.951 OOF**. Public
notebooks were already around 0.952, so the self-only path was not enough.

### Phase B — public-OOF stacking (V3–V11, notebooks 12–20)

The public ecosystem published OOF/test prediction banks. V3 was the first
wide stack over them. Then came a long sequence of incremental changes:

- V4: filtering and source grouping;
- V5: more members, then memory problems;
- V6-80: a low-RAM configuration with 80 public members;
- V7: new target-encoded base members (no gain);
- V8: neural members (no gain);
- V9: more variants (no gain);
- V10: cap 140, pinned independent LM sources;
- V11: source-level rank means, non-negative logistic stacking,
  candidate-of-candidates, and a final top-3 average.

The V11 jump was small but real: **0.952594** nested OOF, versus **0.952421** for
V6-80 and **0.952398** for V3. The public score moved to **0.95306**.

### Phase C — post-V11 attempts (V12–V13, notebooks 21–22)

V12 tried a rank blend with an external ladder CV file. It looked better on the
public LB (0.95379), but it was built on an external submission and was not
chosen.

V13 was the serious independent attempt: a TabM-style neural token model with
per-token LayerNorm, four MLP heads, inner-fold target encoding, and two variants.
It was evaluated against V11 with a strict gate.

It failed:

- new OOF AUC **0.940224**;
- rank correlation **0.866535**;
- nested blend gain **-0.000021**.

The final submission fell back to V11. The private score **0.94877** belongs to
V11, not V13.

---

## 3. What worked

### Fixed folds

Every model was scored on the same 5-fold partition. That made the OOF
comparisons meaningful and prevented accidental "improvements" caused by a
different split.

### Rank-space blending

Model outputs had incompatible scales: probabilities, logits, ranks, and
submission-ready percentiles. Rank-percentile averaging was the only fusion
method that worked consistently across all sources.

### Source-level aggregation

The public members were highly correlated within source groups. Collapsing each
source to a rank mean before stacking reduced variance and stopped one large
public bank from dominating the meta-model.

### Candidate-of-candidates

Instead of choosing one meta-model, V11 built several candidates:

- all-member logistic;
- source-level logistic;
- cluster means;
- top-k means;
- self/public blends;
- rank averages of the best candidates.

The final `cand_mean_top3` was a rank average of the top three candidates, which
was slightly more stable than any single one.

### The gate

The gate is the most valuable artifact from this project. It prevented a weak
neural model from becoming the final submission. The conditions were simple and
auditable:

1. new OOF AUC ≥ 0.950;
2. rank correlation with baseline ≤ 0.995;
3. nested blend gain > 0.00002.

V13 failed conditions 1 and 3. The output recorded `"chosen": "v11_baseline"`.
No judgment call was needed at 1 a.m.

---

## 4. What did not work

### New base models after V6

V7, V8, and V9 added target encoding, neural members, and more variants. Their
nested OOF scores were 0.95231, 0.95233, and 0.95228 — all below V6-80's
0.952421. The extra complexity did not produce extra signal.

### The V13 neural model

The architecture was reasonable, but the data did not reward it. OOF 0.9402 was
too far below the 0.9526 baseline. Low correlation (0.867) was not enough. A
blend of a strong model and a weak, decorrelated model is still a blend with a
weak component.

### Public-LB chasing

Some public 0.958 notebooks used rank shifts, zero-fraud floors, and anchors
from other submissions. The published stack we inspected had OOF 0.952332,
below V11. The corrections were fitted to the public 20%, not validated on
held-out data. Chasing them would have meant optimizing the wrong objective.

### Hard-coded zero-fraud floors

The Z1–Z14 rules added only **+0.00012** OOF on V11. One missed fraud costs
about **0.0002**. The risk asymmetry is unfavorable, and the rules are brittle.

### External ladder submissions

V12's ladder blend had a higher public score, but it depended on an external
submission file whose provenance and private behavior were unclear. It was not
submitted.

---

## 5. The public/private gap

Public **0.95306** → private **0.94877** is a drop of **0.00429**.

That is not surprising:

- the public split is about 20% of test rows;
- the positive class is rare;
- AUC on a small sample has meaningful variance;
- public-LB probing can overfit the public split.

The private score is the honest estimate of model quality. It is lower than the
public number, and that is normal.

A useful rule of thumb from this competition: **do not treat a 0.004 public
difference as signal unless it is supported by a nested OOF difference.**

---

## 6. What I would do differently

1. **Write down the submission hash immediately.** The final audit only worked
   because the V13 metadata and hashes were preserved. The final file was not
   V13, and that fact was nearly lost.
2. **Gate earlier.** The V13 experiment was expensive. A quick 1-fold sanity
   check would have shown that the new model was around 0.94 and could not pass
   the 0.95 threshold.
3. **Freeze public dataset snapshots.** Public OOF banks change. Exact
   reproduction requires storing the dataset version or hash, not just the
   notebook.
4. **Use repeated CV for the final comparison.** A single 5-fold split is better
   than a public LB, but repeated splits would give a tighter estimate of
   whether V11's +0.0002 over V6-80 is real.
5. **Keep a self-only fallback.** Public OOF data is a rules/licensing gray area.
   A stack that works without external predictions is a safer long-term artifact.
6. **Report the negative result.** V13's failure is more informative than
   another 0.9523 variant.

---

## 7. Final score decomposition

| Component | Value |
|---|---:|
| Best self-only member OOF | ≈0.9511 |
| Best public source OOF | 0.952565 |
| V11 nested OOF | 0.952594 |
| V11 public | 0.95306 |
| V11 private | 0.94877 |
| Final rank | 642 / 3768 |

The gap between the best self member (0.9511) and V11 (0.9526) is about 0.0015.
Most of that came from public OOF diversity, not from a new model. The gap
between V11's public and private scores is about 0.0043, which is larger than
the modeling gain.

The uncomfortable conclusion: **the final ranking was dominated by public-split
noise, not by the last 0.0002 of OOF tuning.**

---

## 8. Was 0.96 possible?

No validated evidence in this project supports a 0.96+ private score.

- The best validated OOF was 0.9526.
- The public 0.958 methods we inspected had lower OOF than V11.
- OSF-style simulations found public-tuned blends lost held-out AUC in 20/20
  cases.
- The predicted private ceiling was around 0.957.

It is possible that a substantially different modeling approach — a better
neural architecture, a different feature representation, or a large ensemble of
independently trained models — could reach higher. It is not possible to claim
that from public-LB post-processing alone.

The honest lesson is that **the public leaderboard is a selection set, not a
measuring instrument**. The private score is the measurement, and it arrives
once.

---

## 9. Final takeaway

The project produced:

- a reproducible CV-safe pipeline;
- a 92-member stack with a nested OOF of 0.952594;
- a public 0.95306 and private 0.94877;
- a clean negative result for a neural diversity attempt;
- an auditable explanation of why the final file was V11.

The gate, the hashes, and the negative result are the parts worth keeping.

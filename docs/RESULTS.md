# Results

## Final result

| Metric | Value |
|---|---|
| Competition | Kaggle Playground Series S6E11 |
| Task | Binary credit-card fraud detection |
| Metric | ROC-AUC |
| Final public AUC | **0.95306** |
| Final private AUC | **0.94877** |
| Final rank | **642 / 3768** |
| Percentile | **top 17.0%** |
| Final candidate | V11 `cand_mean_top3` |
| Final file | `outputs_v13/submission.csv` (V11 baseline after gate FAIL) |

The public → private drop was **-0.00429**. That is large enough to be a warning,
not a bug: the public split is roughly 20% of the test set, and AUC on a small
imbalanced sample is noisy.

---

## Version-by-version

Scores are nested OOF unless noted. A dash means the metric is not available or
the notebook was not scored.

| Version | Main change | Nested OOF | Public | Private | Decision |
|---|---|---|---:|---:|---:|---|
| V3 | first wide public-OOF stack | 0.952398 | 0.95245 | — | baseline |
| V4 | source filtering / cluster candidates | — | — | — | exploration |
| V5 | more members, memory problems | 0.952375 | — | — | superseded |
| V6-80 | 80 publics, low-RAM settings | 0.952421 | — | — | stable |
| V7 | new target-encoded base members | 0.95231 | — | — | no gain |
| V8 | neural tabular members | 0.95233 | — | — | no gain |
| V9 | more variants / sources | 0.95228 | — | — | no gain |
| V10 | cap 140, pinned LM sources | — | ≈0.9525 | — | small gain |
| **V11** | **source-level rank means + non-negative logistic + candidate top-3** | **0.952594** | **0.95306** | **0.94877** | **final** |
| V12 | rank blend with external ladder CV file | 0.95266 (ladder) | 0.95379 (ladder) | — | not used |
| V13 | TabM-style token model, gate required | **0.940224** | — | — | **gate FAIL** |

Notes:

- The V11 **Kaggle baseline OOF** was **0.952605953**, slightly higher than the
  local nested estimate (0.952594185).
- V12's 0.95266 / 0.95379 numbers belong to the external ladder submission, not
  to a model trained here. It was not chosen for the final submission.
- V13 is a negative result; its gate correctly rejected it.

---

## V11 in detail

V11 is a **pure stack**: no base model retraining, no new feature engineering.
It combines:

- **19 self members** from the V2/advanced-plus artifacts;
- **73 public members** from 8 source groups;
- **92 total members**.

The meta-model procedure:

1. Rank-transform every member.
2. Collapse each public source group into a **source-level rank mean**.
3. Fit a **non-negative logistic regression** on probit/rank features with the
   fixed 5-fold split.
4. Build candidate-of-candidates predictions:
   - source means;
   - cluster means at correlation threshold 0.985;
   - top-k means for k ∈ {5, 10, 20, 40};
   - self/public blends;
   - rank averages of the best candidates.
5. Select by nested OOF and accept a candidate average only if it is within
   `0.00005` of the best single candidate.

### Selected candidate

`cand_mean_top3` — rank mean of the top three candidates.

| Candidate | OOF AUC |
|---|---:|
| `cand_mean_top3` | **0.9525941850** |
| `cand_logit_mean_top3` | 0.9525941501 |
| `blend_self_public_w0.9` | 0.9525747202 |
| `public_wide_lm_stack` | 0.9525651344 |
| `all_src_lr_C0.15` | 0.9525455399 |
| `public_wide_stack` | 0.9525042683 |
| `cand_family_mean` | 0.9525049980 |
| `all_lr_C0.15` | 0.9524519548 |
| `all_cluster_lr_C0.15` | 0.9524431524 |
| `public_src_lr_C0.15` | 0.9524398786 |

Self-only and public-only candidates were weaker:

| Candidate | OOF AUC |
|---|---:|
| `self_lr_C0.15` | 0.9513190 |
| `self_mean` | 0.9508230 |
| `public_lr_C0.15` | 0.9523905 |
| `public_mean` | 0.9510506 |

This is the core result: **the self-only model was not competitive with the
public stack**, and the public stack was only slightly better than the best
single public wide-stack artifact. The gain from aggregation is real but small.

### Source counts

| Role | Members |
|---|---:|
| public | 73 |
| self | 19 |
| **total** | **92** |

`public_sources` in the metadata: `compact-lm-seed7`, `gpt2-seed2026`,
`masa-gpt2`, `megayak-lm`, `oof-bank`, `public-stack`, `sanikamal-gbdt`,
`weni-pack`.

---

## V13: the negative result

V13 was an independent neural model, not a stack member:

- one token per numeric/categorical feature;
- per-token LayerNorm;
- four MLP heads averaged;
- inner-fold target encoding;
- 5 folds × 2 variants (`te`, `raw`) × 1 seed.

| Metric | Value |
|---|---:|
| New OOF AUC | **0.940224** |
| Rank correlation with V11 | 0.866535 |
| Nested blend OOF AUC | 0.952585 |
| Nested gain vs V11 | **-0.000021** |
| Gate | **FAIL** |
| Chosen output | `v11_baseline` |

The model was decorrelated enough (0.867 < 0.995) but simply too weak. The gate
required:

1. new OOF AUC ≥ 0.950;
2. rank correlation ≤ 0.995;
3. nested gain > 0.00002.

V13 failed conditions 1 and 3. The output artifacts all record
`"chosen": "v11_baseline"`.

This is a useful result: **diversity cannot rescue a model that is 0.012 AUC
below the baseline**. A more decorrelated but weaker model can still hurt a
blend.

---

## The final-submission audit

The selected Kaggle file was `outputs_v13/submission.csv`. It is byte-for-byte
identical to the V11 baseline:

| File | SHA-256 |
|---|---|
| `submission.csv` | `71ad85101a223c0413939f3d98c00d7c0a0ef06ef8968873992baac79e3e9532` |
| `outputs_v13/submission.csv` | same |
| `submission_v13_baseline.csv` | same |
| `submission_v13_candidate.csv` | same |
| `submission_v13_new_only.csv` | `62d5499b76e671c78e5264004d6c3289748b353c4c4fbc9e005ddda6aaa23cc4` |

So the private **0.94877** is the V11 baseline score. The V13 "new-only"
submission was never selected.

---

## What the public 0.958 scores represent

Three public notebooks reported public scores around **0.95798–0.95801**. Their
published approach is a public-leaderboard post-processing chain: rank shifts,
zero-fraud floors, and anchors from other public submissions. When inspected:

- one published 98-model stack had OOF **0.952332** — below V11;
- a pairwise correction holdout gain was **+0.00011**;
- public checks landed at 0.95800 with multipliers 1.0 / 1.65 and 0.95801 at
  2.5;
- the final public improvement over the preceding notebook was **+0.00002**.

That is a public-leaderboard optimization, not a reproducible model improvement.
It is also fragile: the corrections are fitted to the public 20% and are not
guaranteed to hold on the private 80%. The authors are credited in
[`ATTRIBUTION.md`](ATTRIBUTION.md); the point here is the method, not the
people.

The honest comparison is:

| Approach | Validated OOF | Public |
|---|---:|---:|
| V11 (this repo) | **0.952594** | 0.95306 |
| Public 0.958 chain (own 98-model stack) | 0.952332 | 0.95801 |
| V13 neural | 0.940224 | — |

V11 had the **best validated OOF** of the three. That is why it was submitted.

---

## Hard-floor rules

The public Z1–Z14 zero-fraud rules were evaluated on V11 OOF:

| Variant | OOF AUC | Delta |
|---|---:|---:|
| V11 | 0.9525942 | — |
| V11 + Z1–Z14 floors | 0.9527142 | **+0.00012** |

The gain is tiny. A single missed fraud costs roughly `1 / N_pos ≈ 0.0002` AUC,
so the risk exceeds the expected gain unless the zones are perfect. They are not
used in the final submission.

---

## Ceiling estimate

The OSF-style preregistration analysis performed during the competition found:

- attainable CV around **0.9527**;
- no validated CV recipe for 0.96–0.97;
- public-tuned blends lost held-out AUC in **20/20 simulations**;
- predicted private ceiling around **0.957**.

V11's private 0.94877 is below that ceiling, and the public score was 0.95306.
The gap is consistent with a noisy public split and a final model whose true
quality is around 0.952–0.953.

There is no evidence in this project that 0.96+ private was reachable with the
available signals and CV-safe methods. Claims to the contrary should be treated
as public-LB artifacts until a held-out private score proves otherwise.

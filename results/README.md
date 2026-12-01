# Results

## Final

| Metric | Value |
|---|---:|
| Public AUC | **0.95306** |
| Private AUC | **0.94877** |
| Rank | **642 / 3768** |
| Percentile | **top 17.0%** |
| Model | V11 `cand_mean_top3` |
| Nested OOF | **0.952594** |

The final Kaggle file was `outputs_v13/submission.csv`, but it was byte-for-byte
identical to the V11 baseline because the V13 gate failed. See
[`../docs/RESULTS.md`](../docs/RESULTS.md) for the full audit.

---

## Files

| File | Description |
|---|---|
| `final_rank.png` | Final leaderboard screenshot |
| `metrics_v13.json` | V13 OOF, nested gain, correlation, gate result, chosen fallback |
| `v13_run_metrics.csv` | Per-fold / per-variant V13 run metrics |
| `results_summary.csv` | Version-by-version summary table |

The raw submission CSVs are **not** included. Their hashes are recorded in
[`../docs/RESULTS.md`](../docs/RESULTS.md):

```text
submission.csv                         71ad85101a223c0413939f3d98c00d7c0a0ef06ef8968873992baac79e3e9532
submission_v13_baseline.csv            same
submission_v13_candidate.csv           same
submission_v13_new_only.csv            62d5499b76e671c78e5264004d6c3289748b353c4c4fbc9e005ddda6aaa23cc4
```

---

## Reading `metrics_v13.json`

```json
{
  "baseline_oof_auc": 0.9526059525782171,
  "new_oof_auc": 0.9402236702260791,
  "nested_oof_auc": 0.95258491512658,
  "nested_gain": -2.1037451637173632e-05,
  "rank_correlation": 0.8665351227455634,
  "gate": false,
  "gate_reason": "new AUC 0.940224 < 0.950000; nested gain -0.00002104 <= 0.00002000",
  "chosen": "v11_baseline"
}
```

The important line is `"chosen": "v11_baseline"`. The new model was not
selected, even though its output file is named `submission_v13_candidate.csv`.

---

## What this result means

- V11's nested OOF is **0.952594**, the best validated score in the project.
- The private score **0.94877** is lower than the public score **0.95306** by
  **0.00429**, consistent with a small public split and AUC noise.
- V13's independent neural model reached only **0.940224**. Diversity was not
  enough to rescue it.
- Public 0.958 notebooks had a lower own OOF (0.952332) than V11.

See [`../docs/RESULTS.md`](../docs/RESULTS.md) and
[`../docs/POSTMORTEM.md`](../docs/POSTMORTEM.md) for the details.

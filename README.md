# Kaggle Playground S6E11 — Credit Card Fraud

A **CV-safe tabular fraud pipeline**: feature engineering → model zoo → public-OOF
stacking → a strict gate that keeps a weak model out of the final submission.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Kaggle](https://img.shields.io/badge/Kaggle-Playground%20S6E11-20BEFF)
[![tests](https://github.com/nl03233946-rgb/kaggle-s6e11-fraud/actions/workflows/tests.yml/badge.svg)](https://github.com/nl03233946-rgb/kaggle-s6e11-fraud/actions/workflows/tests.yml)

> **Final result:** public **0.95306** · private **0.94877** · rank **642 / 3768
> (top 17.0%)**.
>
> The final file was `outputs_v13/submission.csv` — which, after a **gate FAIL**,
> was the **V11 baseline**, not the V13 neural model. The gate is the story.

![Final leaderboard rank](results/final_rank.png)

---

## Why this repository exists

Some public S6E11 notebooks reach 0.957–0.958 public scores through post-hoc
rank corrections, hard-coded zero-fraud zones, and anchors taken from other
public submissions. Those techniques can look strong on the public split while
the underlying validated model remains around 0.952 OOF.

This repository takes the opposite approach:

- every model is selected on **fixed-fold nested OOF**, not public LB;
- the final submission is protected by a **gate** and a safe fallback;
- negative results are kept, not hidden;
- public OOF sources are used with attribution and are **not redistributed**;
- the final public/private gap is reported honestly.

It is a post-competition retrospective, not a “0.96 recipe”.

---

## Results

| Version | Idea | Nested OOF | Public | Private | Outcome |
|---|---|---|---|---|---|
| V3 | Public-OOF stacking baseline | 0.952398 | 0.95245 | — | first stable baseline |
| V6-80 | Fewer public members, low RAM | 0.952421 | — | — | stable |
| V7 | New target-encoded base models | 0.95231 | — | — | no gain |
| V8 | Neural tabular members | 0.95233 | — | — | no gain |
| V9 | More variants / sources | 0.95228 | — | — | no gain |
| V10 | Wider public source scan | — | ≈0.9525 | — | small gain |
| **V11** | **Source-level rank mean + non-negative logistic + candidate top-3** | **0.952594** | **0.95306** | **0.94877** | **final / CV-safe** |
| V12 | Blend with external ladder CV file | 0.95266 (ladder) | 0.95379 (ladder) | — | not used |
| V13 | TabM-style neural token model + gate | **0.940224** | — | — | **gate FAIL** |

The V11 Kaggle baseline OOF was **0.952606**. The public → private move was
**-0.00429**, consistent with a 20% public / 80% private split and public-AUC
noise on the order of ±0.004.

### The final-submission audit

`metrics_v13.json` records:

```json
{
  "baseline_oof_auc": 0.9526059525782171,
  "new_oof_auc": 0.9402236702260791,
  "nested_oof_auc": 0.95258491512658,
  "nested_gain": -2.1037451637173632e-05,
  "rank_correlation": 0.8665351227455634,
  "gate": false,
  "chosen": "v11_baseline"
}
```

File hashes confirm it:

| File | SHA-256 |
|---|---|
| `submission.csv` | `71ad85101a223c0413939f3d98c00d7c0a0ef06ef8968873992baac79e3e9532` |
| `submission_v13_baseline.csv` | same |
| `submission_v13_candidate.csv` | same |
| `submission_v13_new_only.csv` | `62d5499b76e671c78e5264004d6c3289748b353c4c4fbc9e005ddda6aaa23cc4` |

So the private **0.94877** belongs to the V11 baseline. V13, if submitted
alone, would likely have been worse. **The gate did its job.**

---

## Repository map

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── .github/workflows/tests.yml
├── notebooks/
│   ├── 01_eda_risk_based_decisions.ipynb
│   ├── 02_model_benchmarking.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_feature_candidates.ipynb
│   ├── 05_best_ensemble.ipynb
│   ├── 06_advanced_recipe.ipynb
│   ├── 07_advanced_plus.ipynb
│   ├── 08_max_score.ipynb
│   ├── 09_max_score_v2.ipynb
│   ├── 10_stack_only.ipynb
│   ├── 11_score_push.ipynb
│   ├── 12_public_stack_v3.ipynb
│   ├── 13_public_stack_v4.ipynb
│   ├── 14_public_stack_v5.ipynb
│   ├── 15_public_stack_v6_lowram.ipynb
│   ├── 16_public_stack_v7.ipynb
│   ├── 17_public_stack_v8_nn.ipynb
│   ├── 18_public_stack_v9.ipynb
│   ├── 19_public_stack_v10.ipynb
│   ├── 20_public_stack_v11_final.ipynb
│   ├── 21_v12_blend_not_used.ipynb
│   └── 22_v13_nn_gate_negative.ipynb
├── src/fraud_stack/
│   ├── __init__.py
│   ├── blending.py
│   ├── io.py
│   └── metrics.py
├── tests/
│   └── test_blending.py
├── docs/
│   ├── DATA.md
│   ├── RESULTS.md
│   ├── POSTMORTEM.md
│   ├── REPRODUCING.md
│   └── ATTRIBUTION.md
├── results/
│   ├── final_rank.png
│   ├── metrics_v13.json
│   ├── v13_run_metrics.csv
│   └── results_summary.csv
└── data/
    └── README.md
```

The `notebooks/` files are **cleaned copies** of the original Kaggle notebooks:
outputs removed, execution counts cleared, and a repository header added. The
originals were not modified.

---

## Notebook guide

| # | Notebook | What it shows |
|---|---|---|
| 01 | EDA & risk-based decisions | Target distribution, risk framing, baseline EDA |
| 02 | Model benchmarking | LightGBM / XGBoost / CatBoost / GLM baseline comparison |
| 03 | Feature engineering | Target encoding, digit features, interactions, model comparison |
| 04 | Feature candidates | Selected feature set + high-potential models |
| 05 | Best ensemble | LightGBM + XGBoost ensemble reproduction |
| 06 | Advanced recipe | Per-value / digit target encoding + GLM-offset boosting |
| 07 | Advanced plus | Advanced recipe + seed bagging + optional public-OOF stack |
| 08 | Max score | Full retrain + deep tabular members + wide OOF stack |
| 09 | Max score v2 | Extra diversity + nonlinear meta-stack |
| 10 | Stack only | Stack-only score push |
| 11 | Score push | Advanced recipe + wide public OOF mega-stack |
| 12–19 | Public stack v3–v10 | Iterations on public OOF sources, RAM caps, neural members |
| **20** | **Public stack v11 final** | **Final CV-safe stack; nested OOF 0.952594** |
| 21 | V12 blend | Blend with external ladder CV file; not used |
| 22 | V13 NN gate | TabM-style token model; OOF 0.9402; gate FAIL (negative result) |

The early notebooks are kept as the actual research trail. Some require
Kaggle-specific input paths or external public OOF datasets; see
[`docs/REPRODUCING.md`](docs/REPRODUCING.md) and [`docs/DATA.md`](docs/DATA.md).
The final V11 notebook is the most self-contained entry point.

---

## The V11 idea

V11 is a **pure stacking** model — no base model retraining.

1. Collect **73 public OOF/test members** from 8 source groups plus **19 self
   members** (92 total).
2. Collapse each source group into a **source-level rank mean** so correlated
   copies do not dominate the meta-model.
3. Fit **non-negative logistic regression** on probit/rank features with fixed
   folds.
4. Build **candidate-of-candidates** predictions (source mean, cluster mean,
   top-k, etc.) and rank-average the best candidates.
5. Select the final candidate by **nested OOF**, not public LB.

The selected candidate was `cand_mean_top3`, nested OOF **0.952594**.

### Why a gate?

A new model is allowed to replace the baseline only if all three conditions hold:

- new OOF AUC ≥ **0.950**;
- rank correlation with the baseline ≤ **0.995**;
- nested blend gain > **0.00002**.

V13 failed the first and third conditions (new OOF 0.9402; nested gain
-0.000021). The output fell back to V11.

---

## Quick start

```bash
git clone <your-repo-url>
cd kaggle-s6e11-fraud

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: run the utility tests
PYTHONPATH=src python -m unittest discover -s tests -v
```

The notebooks were written for Kaggle. Attach the competition data and any
public OOF datasets you have rights to use, then set:

```bash
export FRAUD_DATA_DIR=/path/to/playground-series-s6e11
export S6E11_PUBLIC_DIR=/kaggle/input   # or a local folder with the public OOF banks
```

See [`docs/REPRODUCING.md`](docs/REPRODUCING.md) for the full run order.

---

## Key lessons

1. **Nested OOF is the selection metric.** Public LB is a 20% sample with
   AUC noise around ±0.004; it is not a model-selection set.
2. **Rank-space blending is robust** when model outputs have incompatible
   scales.
3. **Source-level aggregation matters.** Public OOF banks are highly
   correlated; stacking them raw inflates variance.
4. **A gate is more valuable than another model.** V13 was weak; the gate
   prevented it from becoming the final submission.
5. **A weak model with low correlation is still a weak model.** Diversity alone
   does not improve a blend.
6. **Hard-coded zero-fraud floors are not free money.** On V11, the published
   Z1–Z14 rules changed OOF AUC from 0.9525942 to 0.9527142 (+0.00012), while a
   single missed fraud costs roughly 1/N_pos ≈ 0.0002.
7. **Report private scores.** The 0.958 public scores we inspected relied in
   part on public anchors and public-LB probing; one published 98-model stack
   reported OOF 0.9523, below V11.

More detail: [`docs/POSTMORTEM.md`](docs/POSTMORTEM.md).

---

## Data and attribution

Raw competition data, external OOF/test predictions, and final submission
CSVs are **not** included in this repository.

Public OOF model banks and reference notebooks are credited in
[`docs/ATTRIBUTION.md`](docs/ATTRIBUTION.md). Check each dataset’s license and
the competition rules before reusing them. The code in this repository is
released under the MIT License; third-party code and data remain under their
original licenses.

---

## License

MIT — see [`LICENSE`](LICENSE).

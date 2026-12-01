# Notebooks

These are **cleaned, output-free copies** of the notebooks used during Kaggle
Playground S6E11. They are published as a research trail, not as a single
turnkey pipeline.

Every notebook has:

- outputs removed;
- execution counts cleared;
- a repository header cell linking back to the docs;
- valid `nbformat` 4.5 metadata;
- English-only text.

The originals were not modified. Raw data, external OOF arrays, and submission
CSVs are not included.

---

## Index

| # | Notebook | Original filename | Purpose |
|---|---|---|---|
| 01 | `01_eda_risk_based_decisions.ipynb` | `credit-card-fraud-detection-risk-based-decisions.ipynb` | EDA, target distribution, risk framing, baseline decisions |
| 02 | `02_model_benchmarking.ipynb` | `fraud-detection-model-benchmarking.ipynb` | LightGBM / XGBoost / CatBoost / GLM benchmark |
| 03 | `03_feature_engineering.ipynb` | `fraud-detection-feature-engineering.ipynb` | Digit features, target encoding, interactions, model comparison |
| 04 | `04_feature_candidates.ipynb` | `fraud-detection-feature-candidates.ipynb` | Selected feature set and high-potential models |
| 05 | `05_best_ensemble.ipynb` | `fraud-detection-best-ensemble.ipynb` | LightGBM + XGBoost ensemble reproduction |
| 06 | `06_advanced_recipe.ipynb` | `fraud-detection-s6e11-advanced-recipe.ipynb` | Per-value/digit target encoding + GLM-offset boosting |
| 07 | `07_advanced_plus.ipynb` | `fraud-detection-s6e11-advanced-plus.ipynb` | Advanced recipe + seed bagging + optional public stack |
| 08 | `08_max_score.ipynb` | `fraud-detection-s6e11-max-score.ipynb` | Full retrain + deep tabular members + wide OOF stack |
| 09 | `09_max_score_v2.ipynb` | `fraud-detection-s6e11-max-score-v2.ipynb` | Extra diversity + nonlinear meta-stack |
| 10 | `10_stack_only.ipynb` | `fraud-detection-s6e11-stack-only.ipynb` | Stack-only score push |
| 11 | `11_score_push.ipynb` | `fraud-detection-s6e11-score-push.ipynb` | Advanced recipe + wide public OOF mega-stack |
| 12 | `12_public_stack_v3.ipynb` | `fraud-detection-s6e11-public-stack-v3.ipynb` | First wide public-OOF stack (V3) |
| 13 | `13_public_stack_v4.ipynb` | `fraud-detection-s6e11-public-stack-v4.ipynb` | Source filtering / clustering (V4) |
| 14 | `14_public_stack_v5.ipynb` | `fraud-detection-s6e11-public-stack-v5.ipynb` | More public members (V5) |
| 15 | `15_public_stack_v6_lowram.ipynb` | `fraud-detection-s6e11-public-stack-v6-lowram.ipynb` | Low-RAM cap, 80 public members (V6-80) |
| 16 | `16_public_stack_v7.ipynb` | `fraud-detection-s6e11-public-stack-v7.ipynb` | New target-encoded base members (V7) |
| 17 | `17_public_stack_v8_nn.ipynb` | `fraud-detection-s6e11-public-stack-v8-nn.ipynb` | Neural members (V8) |
| 18 | `18_public_stack_v9.ipynb` | `fraud-detection-s6e11-public-stack-v9.ipynb` | More variants / sources (V9) |
| 19 | `19_public_stack_v10.ipynb` | `fraud-detection-s6e11-public-stack-v10.ipynb` | Cap 140 + pinned LM sources (V10) |
| **20** | **`20_public_stack_v11_final.ipynb`** | `fraud-detection-s6e11-public-stack-v11.ipynb` | **Final CV-safe stack; nested OOF 0.952594** |
| 21 | `21_v12_blend_not_used.ipynb` | `fraud-detection-s6e11-v12-blend.ipynb` | Rank blend with an external ladder CV file; not used |
| 22 | `22_v13_nn_gate_negative.ipynb` | `fraud-detection-s6e11-v13-nn.ipynb` | TabM-style neural model; OOF 0.9402; gate FAIL |

---

## Which notebook should I open?

### To understand the result

Start with **20**. It contains the final stack, the candidate list, the nested
OOF selection, and the submission/audit artifacts.

### To reproduce a self-contained model

Start with **06** or **07**. They train their own members and produce
`oof_*` / `test_*` artifacts. They do not require public OOF banks.

### To understand the negative result

Read **22** together with
[`../results/metrics_v13.json`](../results/metrics_v13.json). The gate failure is
the point.

### To see the early feature work

Read **01 → 02 → 03 → 04** in order. The target-encoding experiments and the
risk-flag features are the most reusable parts.

### To see the public-OOF progression

Read **12 → 15 → 19 → 20**. The intermediate V4/V5/V7/V8/V9 notebooks are kept
for completeness, but their scores were below V6 or V11.

---

## Run notes

- All notebooks assume the Kaggle Python image unless stated otherwise.
- The fixed split is `StratifiedKFold(5, shuffle=True, random_state=42)`.
- The stack notebooks expect Kaggle-style `/kaggle/input` paths; override with
  environment variables.
- Early notebooks may call `kagglehub.competition_download(...)`; this requires
  internet access and Kaggle credentials.
- V11 is CPU-only. V13 prefers a GPU but supports CPU with
  `S6E11_V13_ALLOW_CPU=1`.
- Memory caps matter: V5/V6 hit Kaggle RAM limits. V6-80 is the low-RAM
  reference.

See [`../docs/REPRODUCING.md`](../docs/REPRODUCING.md) for the full sequence and
environment variables.

---

## What was removed

Only **outputs and execution counts** were removed. Code, markdown, and cell
order are preserved. The original notebooks remain in the private working
directory; they are not part of this repository.

If a notebook references a local path such as `/kaggle/input/your-v2-output`,
that is an original run artifact, not a secret. Set the corresponding
environment variable or attach the dataset before running.

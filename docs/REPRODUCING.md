# Reproducing

This repository is a cleaned post-competition export. The notebooks were written
for Kaggle and some of them expect Kaggle-style input paths. This guide explains
what is reproducible, what is not, and which environment variables control each
run.

---

## 1. Environment

### Local

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+ is recommended. A CUDA GPU is optional; V13 can run on CPU, but
training will be slow.

### Kaggle

The original runs used the Kaggle Python image. A GPU is useful for CatBoost and
the V13 neural model. The V11 stack is CPU-only.

### Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Expected: **17 tests pass**. These tests cover the reusable rank/gate helpers,
the SHA-256 audit helper, and do not require competition data.

---

## 2. Data

Download the competition from Kaggle:

```python
import kagglehub

path = kagglehub.competition_download("playground-series-s6e11")
```

You need:

```text
train.csv
test.csv
sample_submission.csv
```

The expected schema is documented in [`DATA.md`](DATA.md). The raw CSVs are not
included in this repository.

### Fixed folds

All notebooks use:

```python
StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

The V11 notebook writes the assignment to `fold_ids.npy`. Do not regenerate
folds with a different seed if you want to compare against the published OOF
scores.

---

## 3. Run order

The notebooks are numbered in the order they were developed, not in the order a
new user should run them.

### Phase A — base models

| Notebook | Purpose | Output |
|---|---|---|
| `01_eda_risk_based_decisions.ipynb` | EDA and risk framing | figures/tables only |
| `02_model_benchmarking.ipynb` | model benchmark | validation scores |
| `03_feature_engineering.ipynb` | feature experiments | validation scores |
| `04_feature_candidates.ipynb` | selected features | candidate scores |
| `05_best_ensemble.ipynb` | LGB + XGB ensemble | submission |
| `06_advanced_recipe.ipynb` | advanced recipe | OOF/test members |
| `07_advanced_plus.ipynb` | advanced recipe + bagging | OOF/test members |
| `08_max_score.ipynb` | wide retrain + stack | OOF/test members |
| `09_max_score_v2.ipynb` | extra diversity | OOF/test members |
| `10_stack_only.ipynb` | stack-only push | submission |
| `11_score_push.ipynb` | wide public stack | submission |

The exact artifacts vary by notebook. The key files for V11 are the V2-style
artifacts:

```text
oof_all_predictions.csv
test_all_rank_predictions.csv
fold_ids.npy
metadata_all.json
```

or the advanced-plus equivalents:

```text
oof_plus_predictions.csv
test_plus_rank_predictions.csv
fold_ids.npy
metadata_plus.json
```

### Phase B — public-OOF stacks

| Notebook | Purpose | Notes |
|---|---|---|
| `12_public_stack_v3.ipynb` | first wide stack | 108 public members |
| `13_public_stack_v4.ipynb` | filtering / clusters | superseded |
| `14_public_stack_v5.ipynb` | more members | memory issues |
| `15_public_stack_v6_lowram.ipynb` | low-RAM cap | 80 public members |
| `16_public_stack_v7.ipynb` | new base members | no gain |
| `17_public_stack_v8_nn.ipynb` | neural members | no gain |
| `18_public_stack_v9.ipynb` | more variants | no gain |
| `19_public_stack_v10.ipynb` | cap 140 + LM pins | small gain |
| **`20_public_stack_v11_final.ipynb`** | **final CV-safe stack** | **0.952594 nested OOF** |

### Phase C — post-final attempts

| Notebook | Purpose | Notes |
|---|---|---|
| `21_v12_blend_not_used.ipynb` | ladder blend | external file; not used |
| `22_v13_nn_gate_negative.ipynb` | neural diversity + gate | gate FAIL |

---

## 4. Reproducing V11 (final)

V11 is a **stack-only** notebook. It does not retrain base models. It needs:

1. competition `train.csv` and `test.csv` (labels/IDs only);
2. the V2 or advanced-plus OOF/test artifacts;
3. optional public OOF/test banks, if you have the rights to use them;
4. the same fixed folds.

### Kaggle recipe

1. Attach the competition.
2. Attach the output dataset that contains `oof_all_predictions.csv`,
   `test_all_rank_predictions.csv`, and `fold_ids.npy`.
3. Attach the public OOF/test datasets you intend to use. The original run used
   the source groups listed in [`DATA.md`](DATA.md).
4. Open `notebooks/20_public_stack_v11_final.ipynb`.
5. Set the configuration cell values. In Kaggle, the paths look like:

```python
FRAUD_DATA_DIR = "/kaggle/input/playground-series-s6e11"
FRAUD_PRIOR_DIR = "/kaggle/input/your-v2-output/plus"
S6E11_PUBLIC_DIR = "/kaggle/input"
FRAUD_STACK_OUTPUT_DIR = "outputs_stack_v11"
```

6. Run all. CPU is sufficient. A 16 GB Kaggle kernel may need a lower member cap.
7. Upload `outputs_stack_v11/submission.csv`.

### Environment variables

V11 recognizes:

| Variable | Default | Meaning |
|---|---|---|
| `FRAUD_DATA_DIR` | auto-detect | folder with `train.csv` / `test.csv` |
| `FRAUD_PRIOR_DIR` | auto-detect | V2 / advanced-plus artifact folder |
| `S6E11_PUBLIC_DIR` | `/kaggle/input` | root scanned for public OOF/test pairs |
| `FRAUD_STACK_OUTPUT_DIR` | `outputs_stack_v11` | output folder |
| `S6E11_FOLDS` | `5` | number of folds |
| `S6E11_STACK_MAX_MEMBERS` | `140` | public member cap |
| `S6E11_STACK_PUBLIC_STACKS` | `1` | use public wide-stack artifacts |
| `S6E11_STACK_NONNEG` | `1` | non-negative logistic meta-model |
| `S6E11_STACK_C` | `0.05,0.1,0.15,0.2` | meta-model regularization grid |
| `S6E11_STACK_CAND_BLEND_K` | `3,5,8` | candidate average sizes |
| `S6E11_V11_PREFER_BLEND` | `1` | allow candidate rank averaging |
| `S6E11_V11_BLEND_MARGIN` | `0.00005` | tolerance for candidate averaging |
| `S6E11_ALLOW_FOLD_MISMATCH` | `0` | accept public OOF with a different fold file |

If memory is tight, reduce the cap:

```text
140 -> 120 -> 108 -> 90 -> 80
```

The LM and public-stack sources are pinned, so they survive a lower cap.

### Sanity checks

After the run, inspect `outputs_stack_v11/metadata_stack_v11.json`:

- `public_member_count` should be ≤ the cap;
- `public_sources` should include the LM packs and optionally `public-stack`;
- `bad_sources` should be empty;
- `selected_candidate` should be a candidate, not a raw member;
- `selected_nested_auc` should be around **0.9526** if you used the same data;
- `candidate_scores` should show `cand_mean_top3` near the top.

The exact score will drift if the public datasets have changed. That is expected.

### Self-only fallback

If you do not have rights to the public OOF banks, run V11 with
`S6E11_STACK_SCAN_PUBLIC=0` and no public directory. It will build candidates
from the 19 self members only. Expect a lower score (around 0.9513 for
`self_lr_C0.15`), but the pipeline remains valid and rules-safe.

---

## 5. Reproducing V13 (negative result)

V13 needs:

1. competition data;
2. V11's `oof_stack.npy` and `test_stack.npy`;
3. GPU strongly recommended.

### Kaggle recipe

1. Attach the competition.
2. Attach the V11 output dataset containing `oof_stack.npy` and `test_stack.npy`.
3. Open `notebooks/22_v13_nn_gate_negative.ipynb`.
4. Set:

```python
S6E11_INPUT_ROOT = "/kaggle/input"
S6E11_V13_OUT = "outputs_v13"
S6E11_V13_DEVICE = "cuda"
S6E11_V13_SEEDS = "42"
```

5. Run all. The notebook writes:

```text
outputs_v13/metrics_v13.json
outputs_v13/v13_run_metrics.csv
outputs_v13/submission.csv
outputs_v13/submission_v13_baseline.csv
outputs_v13/submission_v13_candidate.csv
outputs_v13/submission_v13_new_only.csv
```

6. Read `metrics_v13.json`. With the original data, the result was:

```json
{
  "new_oof_auc": 0.9402236702260791,
  "nested_oof_auc": 0.95258491512658,
  "nested_gain": -2.1037451637173632e-05,
  "rank_correlation": 0.8665351227455634,
  "gate": false,
  "chosen": "v11_baseline"
}
```

The fallback is intentional. If your environment reproduces a materially
different OOF, check the fold assignment and the V11 baseline arrays first.

### V13 environment variables

| Variable | Default | Meaning |
|---|---|---|
| `S6E11_INPUT_ROOT` | `/kaggle/input` | root containing competition + V11 outputs |
| `S6E11_DATA_DIR` | auto-detect | competition folder |
| `S6E11_V13_OUT` | `outputs_v13` | output folder |
| `S6E11_V13_FOLDS` | `5` | folds |
| `S6E11_V13_EPOCHS` | `20` | max epochs |
| `S6E11_V13_PATIENCE` | `4` | early stopping patience |
| `S6E11_V13_BATCH` | `4096` | batch size |
| `S6E11_V13_LR` | `0.0012` | learning rate |
| `S6E11_V13_HIDDEN` | `320` | hidden width |
| `S6E11_V13_D_TOKEN` | `32` | token width |
| `S6E11_V13_HEADS` | `4` | MLP heads |
| `S6E11_V13_VARIANTS` | `te,raw` | feature variants |
| `S6E11_V13_SEEDS` | `42` | seeds |
| `S6E11_V13_MIN_NEW_AUC` | `0.9500` | gate threshold |
| `S6E11_V13_MAX_CORR` | `0.995` | gate correlation ceiling |
| `S6E11_V13_MIN_GAIN` | `0.00002` | gate nested-gain threshold |

---

## 6. Common failure modes

### `FileNotFoundError: Cannot find train.csv and test.csv`

Attach the competition or set `FRAUD_DATA_DIR` explicitly. `kagglehub` fallback
requires internet access and Kaggle credentials.

### `fold_ids (1).npy` not found

Kaggle sometimes renames an attached file on collision. V13 does not depend on a
specific filename; it recomputes the fixed split itself. V11 looks for a prior
`fold_ids.npy`; if yours is renamed, copy it to the expected name or set
`FRAUD_PRIOR_DIR` to the containing folder.

### Memory restart

Lower `S6E11_STACK_MAX_MEMBERS` and close LightGBM meta options. V6-80 is the
known low-RAM reference (80 public members). V11 at 73 public members was enough
to reach 0.952594.

### Public OOF fold mismatch

V11 checks public fold files against its own partition. If a source disagrees,
it is dropped. Do not set `S6E11_ALLOW_FOLD_MISMATCH=1` unless you understand the
leakage risk.

### Scores differ from the published ones

Public datasets are mutable. The exact V11 OOF depends on the same snapshots.
Pin or hash your public inputs if exact reproduction matters.

### Final file is not the new model

That is the gate working. Check `metrics_v13.json` and `chosen`. A failing new
model should produce the V11 baseline, not a new submission.

---

## 7. Audit checklist

Before trusting any final submission:

- [ ] fold assignment is the fixed `StratifiedKFold(5, shuffle=True, random_state=42)`;
- [ ] no OOF row is predicted by a model trained on that row;
- [ ] public members were checked for fold agreement;
- [ ] no stacked output was fed back into the stack as a base member;
- [ ] gate metrics are recorded, not just the submission CSV;
- [ ] SHA-256 of the selected file is recorded;
- [ ] the selected candidate's OOF is better than the fallback, not just the public LB;
- [ ] external-data rules and licenses are respected.

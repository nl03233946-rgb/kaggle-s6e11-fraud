# Data

## Competition data

The competition is **Kaggle Playground Series S6E11 — Predicting Credit Card
Fraud**.

| Split | Rows | Columns | Notes |
|---|---:|---:|---|
| `train.csv` | 699,960 | 26 | includes `id` and target `is_fraud` |
| `test.csv` | 299,984 | 25 | includes `id`, no target |
| `sample_submission.csv` | 299,984 | 2 | expected `id,is_fraud` |

The target is binary and highly imbalanced: **1.67% fraud** in train. The metric
is **ROC-AUC**.

The features describe individual card transactions and include:

- monetary fields such as `amount_usd` and `account_balance_usd`;
- transaction-velocity fields such as `txn_count_last_24h` and
  `hours_since_last_txn`;
- geography and timing fields such as `distance_from_home_km`,
  `time_of_day_hour`, and `day_of_week`;
- merchant risk and categorical fields;
- risk flags such as `is_foreign_transaction`, `is_new_merchant`, `used_vpn`,
  `ip_country_mismatch`, `billing_shipping_mismatch`, and
  `is_ai_generated_scam_attempt`.

The notebooks use `id` only for alignment and submission. They never use it as a
feature.

### Getting the data

The competition data is **not** included in this repository. Download it from
Kaggle after accepting the competition rules:

```python
import kagglehub

path = kagglehub.competition_download("playground-series-s6e11")
print(path)
```

Or attach the competition in a Kaggle notebook. The final V11 notebook looks for
`train.csv` and `test.csv` in:

1. `FRAUD_DATA_DIR`;
2. `/kaggle/input/competitions/playground-series-s6e11`;
3. `/kaggle/input/playground-series-s6e11`;
4. `/kaggle/input`;
5. the current directory or `./data`;
6. any `train.csv` below `/kaggle/input`.

---

## Fixed validation split

Every model in this repository uses the same split:

```python
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

The V11 notebook writes the fold assignment to `fold_ids.npy`. Reusing one split
is what makes OOF scores across V3–V13 comparable. Public OOF banks whose fold
file disagrees with this partition are dropped by default; the escape hatch is
`S6E11_ALLOW_FOLD_MISMATCH=1`, which should not be used casually.

---

## External public OOF data

V11 uses **73 public OOF/test members** from 8 source groups. These are
predictions published by other Kagglers as datasets. They are external data and
must be evaluated against both the competition rules and each dataset's license.

The source groups recorded in `metadata_stack_v11.json` are:

| Source group | Count in V11 | Role |
|---|---:|---|
| `oof-bank` | 57 | broad tree / GLM / neural OOF bank |
| `weni-pack` | 6 | BPE / RealMLP / TabM members |
| `sanikamal-gbdt` | 4 | LightGBM / XGBoost / CatBoost baselines |
| `public-stack` | 2 | public wide-stack nested OOF/test artifacts |
| `megayak-lm` | 1 | target-first language model |
| `gpt2-seed2026` | 1 | GPT-2 target-first OOF |
| `masa-gpt2` | 1 | GPT-2 target-first OOF |
| `compact-lm-seed7` | 1 | compact LM OOF |

The known public datasets and notebooks behind these groups are listed in
[`ATTRIBUTION.md`](ATTRIBUTION.md). The **arrays themselves are not
redistributed** here: they are large, and their licenses belong to their
authors. To reproduce V11 exactly you need the same public dataset snapshots
attached under `S6E11_PUBLIC_DIR`.

If you want a self-contained pipeline, use only the 19 self members from the
V2/advanced-plus artifacts. That path avoids external predictions entirely and
is the conservative option under most competition rules.

### Fold checks

V11 checks public OOF files against the fixed fold assignment where a fold file
is available. `fold_checks` in `metadata_stack_v11.json` reported 1.0 for
`masa-gpt2` and `oof-bank`, and `bad_sources` was empty. The artifact scanner
also skips files that look like stacked outputs or submissions, to avoid
feeding a prior blend back into the meta-model.

---

## Generated artifacts

The notebooks produce large artifacts that are intentionally **not committed**:

| Artifact | Produced by | Contents |
|---|---|---|
| `fold_ids.npy` | model / stack notebooks | fixed 5-fold assignment |
| `oof_*.csv`, `test_*.csv` | base-model notebooks | member-level OOF/test predictions |
| `submission_*.csv` | every model notebook | candidate submissions |
| `oof_stack.npy`, `test_stack.npy` | V11 | final stack OOF / test predictions |
| `members_stack.csv` | V11 | member list with OOF AUC and source |
| `metadata_stack_v11.json` | V11 | sources, candidates, selected candidate |
| `metrics_v13.json` | V13 | gate metrics and chosen fallback |

`final_s6e11/` in the original working directory keeps a small audit archive:
the final retrospective, rank screenshot, V13 metrics, and hashes. It is not
part of this repository.

---

## Zero-fraud zones

A recurring public-notebook trick is to force certain rows to a near-zero fraud
probability ("hard floors"). On this dataset:

- **66,749 train rows** belong to deterministic zero-fraud zones;
- **28,548 test rows** would be floored.

Applying the published Z1–Z14 rules to V11 OOF moved AUC from **0.9525942** to
**0.9527142**, a gain of **+0.00012**. One additional missed fraud costs roughly
`1 / N_pos ≈ 0.0002` AUC. That asymmetry is why the final submission does not
use hard floors. See [`POSTMORTEM.md`](POSTMORTEM.md).

---

## Privacy and credentials

No Kaggle credentials, API tokens, personal data, or private datasets are
included. The public notebooks were run under the competition's Kaggle
environment; this repository only contains cleaned code and aggregate metrics.

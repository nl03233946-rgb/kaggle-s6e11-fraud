# Data

This directory is intentionally empty. Raw competition data and external
prediction arrays are **not** redistributed in this repository.

## What belongs here

If you want to run the notebooks locally, place the competition files here:

```text
data/
├── train.csv
├── test.csv
└── sample_submission.csv
```

Download them from Kaggle after accepting the S6E11 rules:

```python
import kagglehub

path = kagglehub.competition_download("playground-series-s6e11")
print(path)
```

The expected schema and row counts are documented in
[`../docs/DATA.md`](../docs/DATA.md).

## What does not belong here

- `train.csv`, `test.csv`, or `sample_submission.csv` — competition data;
- public OOF/test `.npy`, `.csv`, `.npz`, or `.parquet` files — external data;
- submission CSVs;
- Kaggle credentials, API tokens, or private datasets.

These are ignored by `.gitignore` and should not be committed.

## Why the data is not included

1. **License.** The competition data is governed by Kaggle's competition rules
   and terms; this repository does not claim ownership.
2. **Size.** The OOF banks are large and would make the repository unwieldy.
3. **Attribution.** The public prediction banks belong to their authors. They
   are credited in [`../docs/ATTRIBUTION.md`](../docs/ATTRIBUTION.md), but they
   are not redistributed here.
4. **Rules.** Public OOF/test predictions are external data. Their use must
   comply with the competition rules and each dataset's license.

If you only want a rules-safe run, use the self-only fallback described in
[`../docs/REPRODUCING.md`](../docs/REPRODUCING.md).

# Attribution

This project would not exist without the Kaggle Playground community. Public
notebooks, public OOF prediction banks, and public discussion shaped the feature
ideas, the stacking design, and the decision to stop chasing the public
leaderboard.

No third-party prediction arrays, datasets, or private submissions are
redistributed in this repository. The notebooks are cleaned copies of the
author's own work; code from public sources is credited below where it informed
the approach.

---

## Competition

- **Kaggle Playground Series S6E11 — Predicting Credit Card Fraud**
- Competition: <https://www.kaggle.com/competitions/playground-series-s6e11>
- Rules: <https://www.kaggle.com/competitions/playground-series-s6e11/rules>
- Data: not included; download from Kaggle after accepting the rules.
- Metric: ROC-AUC.
- Final result: public 0.95306, private 0.94877, rank 642 / 3768.

The competition dataset is synthetic and is governed by Kaggle's competition
rules and terms. This repository does not claim any ownership over it.

---

## Public notebooks referenced

These notebooks were read for ideas and for comparison. They are not vendored
here, and their code remains under their authors' terms.

| Author | Notebook | Link |
|---|---|---|
| Rishabh Bafna | S6E11 Minimal Essential SOTA Pipeline | <https://www.kaggle.com/code/rishabhbafnaiiitd/s6e11-minimal-essential-sota-pipeline> |
| Areeb | S6E11 The Small Rank Shift That Hit 0.95799 | <https://www.kaggle.com/code/areebbb/s6e11-the-small-rank-shift-that-hit-0-95799> |
| kalidenaiarys | S6E11 Fraud Public Reference and Holdout Blend | <https://www.kaggle.com/code/kalidenaiarys/s6e11-fraud-public-reference-and-holdout-blend> |
| kalidenaiarys | S6E11 Independent Fold Check 0.95801 LB | <https://www.kaggle.com/code/kalidenaiarys/s6e11-independent-fold-check-0-95801-lb> |
| goodpjw2008 | S6E11 Part 12 Wide Stack 2nd LM LB 0.95298 | <https://www.kaggle.com/code/goodpjw2008/s6e11-part-12-wide-stack-2nd-lm-lb-0-95298> |
| goodpjw2008 | S6E11 LM Ladder — Ladder Meets Stack LB 0.95432 | <https://www.kaggle.com/code/goodpjw2008/s6e11-lm-ladder-ladder-meets-stack-lb-0-95432> |
| megayak | S6E11 Per-Value Digit TE Shallow Tree Stack | <https://www.kaggle.com/code/megayak/s6e11-per-value-digit-te-shallow-tree-stack> |

These public notebooks were used as **reference points** for ideas and
comparison. The final strategy was selected on nested OOF, not on public-LB
post-processing. See [`RESULTS.md`](RESULTS.md) for the comparison.

---

## Public OOF / test datasets

The V11 stack used public OOF/test prediction banks. The following datasets are
known to have been attached or inspected during the competition:

| Dataset | Link |
|---|---|
| alexchilton / s6e11-oof-predictions | <https://www.kaggle.com/datasets/alexchilton/s6e11-oof-predictions> |
| georgymamarin / s6e11-audited-glm-offset-blend | <https://www.kaggle.com/datasets/georgymamarin/s6e11-audited-glm-offset-blend> |
| goodpjw2008 / s6e11-fraud-series-artifacts | <https://www.kaggle.com/datasets/goodpjw2008/s6e11-fraud-series-artifacts> |
| goodpjw2008 / s6e11-oof-bank | <https://www.kaggle.com/datasets/goodpjw2008/s6e11-oof-bank> |
| masayakawamata / s6e11-gpt2-target-first-oof | <https://www.kaggle.com/datasets/masayakawamata/s6e11-gpt2-target-first-oof> |
| mathsonchain / s6e11-fraud-oof-test-17-single-models | <https://www.kaggle.com/datasets/mathsonchain/s6e11-fraud-oof-test-17-single-models> |
| megayak / s6e11-target-first-lm | <https://www.kaggle.com/datasets/megayak/s6e11-target-first-lm> |
| queyrusi / fraud-shared-digit-cnn-weights | <https://www.kaggle.com/datasets/queyrusi/fraud-shared-digit-cnn-weights> |
| sadamtorres / ps-s6e11-tabpfn-gbdt-oof-test-pairs | <https://www.kaggle.com/datasets/sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs> |
| sk20220623 / s6e11-oof-predictions | <https://www.kaggle.com/datasets/sk20220623/s6e11-oof-predictions> |
| sometimessubodh / ps6e11-dataset | <https://www.kaggle.com/datasets/sometimessubodh/ps6e11-dataset> |

The exact source-group aliases used by V11 are:

```text
oof-bank, weni-pack, sanikamal-gbdt, public-stack,
megayak-lm, gpt2-seed2026, masa-gpt2, compact-lm-seed7
```

Where an alias cannot be mapped to a verifiable upstream dataset after the
competition, no URL is asserted. The aliases are preserved because
`metadata_stack_v11.json` uses them.

### Important

- Public OOF/test predictions are **external data**. Their use must comply with
  the competition rules and the dataset licenses.
- They are **not included** in this repository.
- Do not upload another participant's finished prediction file as your own
  submission.
- If you reuse these datasets, cite the original authors and follow their
  license terms.

The official S6E11 rules allow public external data/models that are publicly
available, equally accessible, and low-cost, but they do not explicitly
authorize submitting another participant's finished prediction file. The
conservative path is the self-only fallback described in
[`DATA.md`](DATA.md).

---

## Open-source libraries

This project relies on:

- NumPy and SciPy — numerical computing;
- pandas — tabular data;
- scikit-learn — metrics, folds, logistic regression;
- LightGBM — gradient boosting;
- XGBoost — gradient boosting;
- CatBoost — gradient boosting;
- PyTorch — V13 neural model;
- kagglehub — competition download;
- matplotlib / seaborn — EDA figures (where used).

Each library remains under its own license. No library code is vendored in this
repository.

---

## Agent / tooling acknowledgment

The repository was assembled with the help of **Claude (Anthropic)** for notebook
cleaning, documentation, test scaffolding, and the final audit. All modeling
decisions, competition runs, and submissions were made by the author. The
negative V13 result and the gate failure are reported as observed.

---

## Citation

If you reference this work, please cite the repository and the competition:

```bibtex
@misc{liu2026s6e11fraud,
  author = {Liu, Stella},
  title = {Kaggle Playground S6E11 — Credit Card Fraud: A CV-Safe Stacking Retrospective},
  year = {2026},
  howpublished = {GitHub repository},
  note = {Public 0.95306, private 0.94877, rank 642/3768}
}

@misc{kaggle_s6e11,
  author = {{Kaggle}},
  title = {Playground Series S6E11: Predicting Credit Card Fraud},
  year = {2026},
  howpublished = {\url{https://www.kaggle.com/competitions/playground-series-s6e11}}
}
```

---

## License separation

- **Original code in this repository:** MIT, see [`../LICENSE`](../LICENSE).
- **Third-party notebooks, datasets, and prediction arrays:** their original
  licenses; not covered by the MIT license.
- **Competition data:** Kaggle competition terms.

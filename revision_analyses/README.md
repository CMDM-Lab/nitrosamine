# revision_analyses

Robustness, reliability and external-validation analyses supporting Tables S8–S15
of the Supplementary Information and Table 6 of the main text.

Everything here **reads** from `data/` and the original study scripts; nothing is written
back into them. Each script writes its outputs to a `results/` directory it creates on
first run.

```
revision_analyses/
├── code/       analysis scripts (run from inside code/)
└── README.md   this file
```

**The outputs are not redistributed here.** Every number they produce is printed in
Supplementary Tables S8–S15 and in Table 6 of the main text, so the results remain fully
inspectable in the paper; the code is provided so they can be regenerated.

## Environment

```
python 3.14 · scikit-learn 1.9.0 · pandas 3.0.5 · numpy · scipy · matplotlib · joblib · rdkit
```

**The training scripts fix no random seed.** A refit therefore reproduces the reported
figures to within the spread given in Supplementary Table S9, not exactly. The serialized
models behind the published numbers are held by the authors and are available on request.

## The two models

| | training data | encoding | `max_depth` |
|---|---|---|---|
| **Model 1** | 239-compound N-nitroso subset, folds 2+3, balanced with analogs at **TC 0.65** | PubChem 881 bits | 4 |
| **Model 2** | analog-only dataset at **TC 0.70**, balanced by oversampling | PubChem 881 bits | 22 |

Both are rebuilt with `codes/RF_NitroOnly.py` from the augmented datasets, which are
themselves rebuilt from `data/Data_N.csv` and `data/PsuedoData.csv` with `codes/PsuedoData.py`.

Split coding in `data/Data_N.csv`, column `Fold`: `1` = held-out test, `2` = CV fold 1,
`3` = CV fold 2.

| stratum | test | fold 1 | fold 2 |
|---|---|---|---|
| Ames-negative nitrosamines | 16 | 8 | 7 |
| Ames-positive nitrosamines | 62 | 73 | 73 |
| Ames-negative non-nitrosamines | 928 | 1083 | 1083 |
| Ames-positive non-nitrosamines | 1309 | 1527 | 1527 |

## Scripts

Six of the sixteen run against this repository as it stands. Seven load a serialized model
(see above) and seven read intermediate files from the full study working tree — raw
random-forest logs, per-fold test files, the balancing folder — which is not redistributed;
some scripts need both. Every figure they produce is reported in Supplementary Tables
S8–S15 and Table 6, so nothing is withheld from inspection; what is not redistributed is
the means to regenerate it without refitting.

Legend: ✅ runs from this repository · 🔑 needs a serialized model · 📁 needs the full study tree

| script | needs | what it answers | main outputs |
|---|---|---|---|
| `common.py` | — | shared paths, Tanimoto, Wilson intervals, metric block | — |
| `00_verify_models.py` | 🔑 | do the serialized models reproduce the published confusion matrices? | `00_model_verification.csv` |
| `01_applicability_domain.py` | 🔑 📁 | formal applicability domain, coverage, in- vs out-of-domain performance | `01_AD_*.csv`, `01_AD_similarity_distribution.png` |
| `02_performance_intervals.py` | 🔑 📁 | 95% Wilson intervals and confusion matrices for every run; AUROC with bootstrap CI, Brier, calibration | `02_all_models_with_CI.csv`, `02_probability_metrics.csv`, `02_calibration.csv/.png` |
| `03_seed_stability_and_ablation.py` | ✅ | spread over 50 unseeded refits; PubChem vs CPCA vs both; rule-based baselines | `03_seed_stability.csv`, `03_baselines.csv` |
| `04_label_noise.py` | ✅ | how noisy are the CPCA-derived analog labels | `04_cpca_vs_ames.csv`, `04_label_noise_rates.csv` |
| `05_hyperparameters_and_folds.py` | 📁 | hyperparameter search space, selected values, fold-to-fold spread, train−validation gap | `05_hyperparameter_search.csv` |
| `06_leakage_check.py` | ✅ | did analog selection ever touch the test set | `06_leakage_check.csv`, `06_analog_nearest_query.csv` |
| `07_lime_stability.py` | 🔑 📁 | SD of LIME coefficients across 10 independent seeds | `07_lime_stability_*.csv` |
| `08_pipeline_audit.py` | 📁 | a filtering bug found in the analog pipeline, and whether it matters | `08_pipeline_audit*.csv` |
| `09_summary.py` | ✅ | pulls every headline number into one table | `09_SUMMARY.csv` |
| `10_eat_concordance.py` | 🔑 | external check against the Enhanced Ames Test, by subclass and domain status | `10_eat_*.csv` |
| `11_selection_optimism.py` | 📁 | how much of Model 1's lead is selection luck; winner's-curse bootstrap | `11_*.csv` |
| `12_hyperparameter_sensitivity.py` | ✅ | do the untuned hyperparameters matter; depth stability across CV schemes | `12_*.csv` |
| `13_label_noise_sensitivity.py` | ✅ | residual label noise at every threshold, and what relabelling costs | `13_*.csv` |
| `14_lime_failure_modes.py` | 🔑 | LIME attributions for the compounds Model 1 gets wrong | `14_*.csv` |
| `15_cpca_head_to_head.py` | 🔑 | head-to-head against the CPCA at both category boundaries, with paired McNemar tests (**Table 6**) | `15_head_to_head.csv`, `15_mcnemar.csv`, `15_eat_cpca_features.csv` |

`07` and `14` take about ten minutes each (logistic regressions on 100,000 × 881 matrices)
and `12` about forty; the rest are seconds.

## Applicability domain — method

Feature space is the 881-bit PubChem fingerprint, i.e. the actual model input. Similarity is
the Tanimoto coefficient; distance is `1 − TC`. Two criteria:

* **Nearest-neighbour similarity (primary).** In-domain if the TC to the closest training
  compound is at least `T`, where `T` is the 5th percentile of the training set's own
  leave-one-out nearest-neighbour similarity. `T = 0.756` for Model 1, `0.828` for Model 2.
* **kNN distance density (secondary).** Sahigara *et al.*, *J. Cheminform.* **5**, 27 (2013);
  `D_AD = mean(d) + Z·SD(d)` over the training set's own mean distance to its `k` nearest
  neighbours, `k = 5`, `Z = 0.5`.

## Comparator boundaries

`15_cpca_head_to_head.py` reports the CPCA comparator at two category boundaries, because
potency categories 4 and 5 share an acceptable intake of 1,500 ng/day while only category 5
is described in FDA's NDSRI guidance as not predicted to be metabolically activated. 53 of
the 239 N-nitroso compounds are category 4, so the choice changes the comparator's behaviour
substantially. Both are reported; the conclusion does not depend on which is used.

## Notes

* The training scripts set no `random_state`, so a single reported figure is one draw from a
  distribution. Supplementary Table S9 gives the spread over 50 refits.
* Re-running the published two-fold depth search selects depth 11, not the deployed 4. The
  criterion is nearly flat there (0.658 at depth 3, 0.660 at 5, 0.664 at 11) but the held-out
  consequence is not: specificity 0.875 at depth 4 against 0.644 at depth 11.
* Label noise in the provisional analog negatives is 73% unconditionally (47/64), 59% at
  TC 0.65 (17/29) and 50% at TC 0.70 (7/14); the denominators are too small to separate the
  last two.
* LIME: FP351 and FP582 carry a deactivating coefficient in every compound of every outcome
  group, false negatives included. The attribution pattern is not a confidence signal.

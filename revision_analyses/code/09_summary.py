# -*- coding: utf-8 -*-
"""Collect the headline numbers from every analysis into one table."""
import os, pandas as pd
from common import RESULTS, save

R = lambda f: pd.read_csv(os.path.join(RESULTS, f))
rows = []
A = lambda topic, finding, value, source: rows.append(
    dict(topic=topic, finding=finding, value=value, source_file=source))

v = R('00_model_verification.csv')
m1 = v.iloc[0]; m2 = v.iloc[1]
A('model identity', 'Model 1 test-set confusion matrix (TP/FN/TN/FP)',
  '%d / %d / %d / %d on 62 positive + 16 negative' % (m1.TP, m1.FN, m1.TN, m1.FP),
  '00_model_verification.csv')
A('model identity', 'Model 2 confusion matrix (TP/FN/TN/FP)',
  '%d / %d / %d / %d on 208 positive + 31 negative' % (m2.TP, m2.FN, m2.TN, m2.FP),
  '00_model_verification.csv')
A('model identity', 'Model 1 analog threshold actually used', 'TC 0.65 (not 0.70)',
  '00_model_verification.csv')

t = R('01_AD_thresholds.csv')
for _, r in t.iterrows():
    A('applicability domain', '%s AD boundary (nearest-neighbour Tanimoto)' % r.model,
      '%.3f; %.1f%% of evaluated compounds in-domain'
      % (r.T_nn_similarity, 100 * r.query_frac_inside_NNsim), '01_AD_thresholds.csv')
p = R('01_AD_performance.csv')
for tag in ('Model 1', 'Model 2'):
    inn = p[p.label.str.startswith(tag) & p.label.str.contains('>=')].iloc[0]
    out = p[p.label.str.startswith(tag) & p.label.str.contains('<')].iloc[0]
    A('applicability domain', '%s accuracy in- vs out-of-domain' % tag,
      '%.3f (n=%d) vs %.3f (n=%d)' % (inn.accuracy, inn.n, out.accuracy, out.n),
      '01_AD_performance.csv')
cs = R('01_AD_casestudy.csv')
for _, r in cs.iterrows():
    A('applicability domain', 'case study: %s (Category %s)' % (r.compound, r.risk_category),
      'NN sim %.3f to Model 1 training set, %s; %s'
      % (r['Model 1_NN_similarity'],
         'IN domain' if r['Model 1_in_domain_NNsim'] else 'OUT of domain',
         r.Ames_dataset_fold), '01_AD_casestudy.csv')

q = R('02_probability_metrics.csv')
for _, r in q.iterrows():
    A('discrimination / calibration', '%s AUROC' % r.model,
      '%.3f (95%% CI %.2f-%.2f)' % (r.AUROC, r.AUROC_lo, r.AUROC_hi),
      '02_probability_metrics.csv')
    A('discrimination / calibration', '%s Brier score vs no-skill baseline' % r.model,
      '%.3f vs %.3f%s' % (r.Brier, r.Brier_baseline,
                          ' (WORSE than baseline)' if r.Brier > r.Brier_baseline else ''),
      '02_probability_metrics.csv')

s = R('03_seed_stability.csv')
for _, r in s.iterrows():
    A('seed stability / ablation', r.configuration,
      'acc %.3f+-%.3f, sen %.3f+-%.3f, spe %.3f+-%.3f over %d refits'
      % (r.accuracy_mean, r.accuracy_sd, r.sensitivity_mean, r.sensitivity_sd,
         r.specificity_mean, r.specificity_sd, r.n_refits), '03_seed_stability.csv')
b = R('03_baselines.csv')
for _, r in b.iterrows():
    A('baselines', r.label, 'sen %.3f, spe %.3f, distance %.3f'
      % (r.sensitivity, r.specificity, r.distance), '03_baselines.csv')

n = R('04_label_noise_rates.csv')
for _, r in n.iterrows():
    A('analog label noise', r.estimate,
      '%.1f%% of CPCA-negative compounds are Ames-positive (95%% CI %.0f-%.0f%%, n=%d)'
      % (100 * r.noise_rate, 100 * r.lo, 100 * r.hi, r.n_CPCA_negative),
      '04_label_noise_rates.csv')

h = R('05_hyperparameter_search.csv')
A('hyperparameters', 'tuned parameters', 'max_depth only, grid 1-99 step 2 (50 values); '
  'n_estimators=100, gini, bootstrap, scikit-learn defaults otherwise',
  '05_hyperparameter_search.csv')
A('hyperparameters', 'fold-to-fold best-score gap across all runs',
  'median %.3f, max %.3f' % (h.score_gap_between_folds.median(),
                             h.score_gap_between_folds.max()), '05_hyperparameter_search.csv')

l = R('06_leakage_check.csv')
for _, r in l.iterrows():
    A('test-set leakage', r.check, str(r.value), '06_leakage_check.csv')

if os.path.exists(os.path.join(RESULTS, '07_lime_stability_features.csv')):
    li = R('07_lime_stability_features.csv')
    for _, r in li.iterrows():
        A('LIME stability', '%s, CID %s' % (r.model, r.CID),
          'FP351 %.3f+-%.3f, FP582 %.3f+-%.3f, between-seed Spearman %.3f, top-10 Jaccard %.2f'
          % (r.FP351_mean, r.FP351_sd, r.FP582_mean, r.FP582_sd,
             r.mean_spearman_between_seeds, r.top10_deactivating_jaccard),
          '07_lime_stability_features.csv')

if os.path.exists(os.path.join(RESULTS, '10_eat_concordance.csv')):
    ec = R('10_eat_concordance.csv')
    for _, r in ec.iterrows():
        if any(k in r.label for k in ('all EAT compounds', 'external only', 'NDSRIs',
                                      'nitrosamines')):
            A('EAT concordance', r.label,
              'sen %.3f, spe %.3f, PPV vs EAT %s (n=%d: %d EAT-positive, %d EAT-negative)'
              % (r.sensitivity, r.specificity,
                 ('%.3f' % r.PPV_vs_EAT) if pd.notna(r.PPV_vs_EAT) else 'n/a',
                 r.n, r.n_pos, r.n_neg), '10_eat_concordance.csv')

a = R('08_pipeline_audit_model1.csv')
A('pipeline audit', 'fold-2 analog filter uses the fold-1 similarity vector',
  '9 valid analogs dropped; refit accuracy %.3f (as shipped) vs %.3f (corrected)'
  % (a.accuracy_mean[0], a.accuracy_mean[1]), '08_pipeline_audit_model1.csv')

out = pd.DataFrame(rows)
save(out, '09_SUMMARY.csv')
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 95)
print(out.to_string(index=False))

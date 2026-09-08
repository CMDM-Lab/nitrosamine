# -*- coding: utf-8 -*-
"""How much of Model 1's reported performance is selection luck?

The 36 configurations of Table 2 were all scored on the same 78-compound test
set, and the configuration with the smallest Euclidean distance to the ideal
point was then reported as Model 1.  The winner of a comparison made on a small
sample is optimistically biased: part of its lead is real and part of it is the
particular way those 78 compounds happen to fall.  This script measures that
part.

Method
  1. Every one of the 36 configurations is refitted here from the deposited
     training files at the max_depth the original two-fold search selected, and
     its per-compound predictions on the held-out set are stored.  Refitting
     rather than reading the logs is what makes step 2 possible: the bootstrap
     has to resample compounds, so it needs predictions, not summary counts.
  2. Non-parametric bootstrap, B resamples of the 78 test compounds stratified
     by Ames result.  In each resample the configuration with the smallest
     distance is selected afresh.  The optimism is the mean gap between that
     winner's distance in the resample and the same configuration's distance on
     the full test set.  Because every configuration is scored on the same
     resampled compounds, the correlation between configurations - which is
     large, they share training data and features - is preserved.
  3. The same bootstrap gives, for each configuration, the probability that it
     would be selected at all.  A configuration selected 8% of the time is not
     a demonstrated winner.

A parametric interval for the distance of every configuration in Tables 2 and 3
is added at the end, from the binomial sampling error of sensitivity and
specificity.  That is what Table S5 was missing.

Outputs
  11_configuration_predictions.csv   per-compound test predictions, 36 configs
  11_selection_optimism.csv          optimism in each metric
  11_selection_frequency.csv         P(selected) per configuration
  11_distance_intervals.csv          bootstrap 95% CI on Dist, Tables 2 and 3
"""
import warnings; warnings.filterwarnings('ignore')
import os
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from common import STUDY, PUBCHEM, CPCA, TEST, metrics_block, save, RESULTS

B = 4000
RNG = np.random.default_rng(20260812)

ENC = {'PubChem': PUBCHEM, 'CPCA': CPCA, 'PubChem + CPCA': CPCA + PUBCHEM}
ENC_TAG = {'PubChem': 'Pubchem', 'CPCA': 'CPCA', 'PubChem + CPCA': 'All'}

# balancing strategy -> file, relative to 3.Randomforest/Proj-1/<scope>/
STRAT = {
    'None':                       'Data_N.csv',
    'Oversampling':               'Data_N_Oversampling.csv',
    'Metabolites':                'Data_N_Metabolites.csv',
    'Metabolites + oversampling': 'Data_N_Metabolites_Oversampling.csv',
    'Analogs':                    os.path.join('TC', 'Data_N_PsuedoData_0.65.csv'),
    'Metabolites + analogs':      'Data_N_PsuedoData+matebolic.csv',
}
SCOPE = {'N-nitroso subset': 'Nitrosamine', 'full Ames dataset': 'All'}

hp = pd.read_csv(os.path.join(RESULTS, '05_hyperparameter_search.csv'))


def depth_for(scope_dir, strat_file, enc_tag):
    """max_depth the original two-fold search selected for this configuration."""
    stem = os.path.basename(strat_file).replace('.csv', '')
    run = '%s_%s' % (stem, enc_tag)
    folder = '3.Randomforest/Proj-1/' + scope_dir
    if os.path.dirname(strat_file):
        folder += '/' + os.path.dirname(strat_file)
    m = hp[(hp.run == run) & (hp.folder == folder)]
    if len(m) != 1:
        raise SystemExit('no unique hyperparameter row for %s in %s (%d found)'
                         % (run, folder, len(m)))
    return int(m.iloc[0]['selected_depth'])


# ---------------------------------------------------------------- 1. refit the grid
rows, preds, y_test = [], {}, None
print('refitting the 36 configurations of Table 2')
for scope_label, scope_dir in SCOPE.items():
    for strat, fname in STRAT.items():
        path = os.path.join(STUDY, '3.Randomforest', 'Proj-1', scope_dir, fname)
        d = pd.read_csv(path, low_memory=False)
        # the held-out set is always the 78 N-nitroso compounds with Fold == 1
        te = d[(d['Fold'] == TEST) & (d['Nitro'] == 1)]
        tr = d[d['Fold'] != TEST] if scope_dir == 'All' else \
             d[(d['Fold'] != TEST) & (d['Nitro'] == 1)]
        assert len(te) == 78, '%s: test n=%d' % (path, len(te))
        yte = te['Ames result'].to_numpy().astype(int)
        y_test = yte if y_test is None else y_test
        assert (yte == y_test).all(), 'test set differs between configurations'
        for enc, cols in ENC.items():
            depth = depth_for(scope_dir, fname, ENC_TAG[enc])
            clf = RandomForestClassifier(max_depth=depth, n_estimators=100,
                                         criterion='gini', n_jobs=-1, random_state=0)
            clf.fit(tr[cols].to_numpy(), tr['Ames result'].to_numpy())
            p = clf.predict(te[cols].to_numpy()).astype(int)
            key = '%s | %s | %s' % (enc, strat, scope_label)
            preds[key] = p
            m = metrics_block(yte, p, key)
            m['max_depth'] = depth
            m['n_train'] = len(tr)
            rows.append(m)
            print('  %-58s depth %-3d acc %.3f spe %.3f sen %.3f dist %.3f'
                  % (key, depth, m['accuracy'], m['specificity'],
                     m['sensitivity'], m['distance']))

grid = pd.DataFrame(rows)
P = pd.DataFrame(preds)
P.insert(0, 'Ames result', y_test)
save(P, '11_configuration_predictions.csv')

SELECTED = 'PubChem | Analogs | N-nitroso subset'          # Model 1
assert SELECTED in preds

# ---------------------------------------------------------------- 2. bootstrap
keys = list(preds.keys())
M = np.vstack([preds[k] for k in keys])                    # 36 x 78
y = np.asarray(y_test)
pos = np.where(y == 1)[0]
neg = np.where(y == 0)[0]


def metrics_from(idx):
    """sensitivity, specificity, accuracy, distance for every configuration."""
    yy = y[idx]
    pp = M[:, idx]
    tp = ((pp == 1) & (yy == 1)).sum(1)
    tn = ((pp == 0) & (yy == 0)).sum(1)
    npos, nneg = (yy == 1).sum(), (yy == 0).sum()
    sen = tp / npos
    spe = tn / nneg
    acc = (tp + tn) / len(idx)
    dist = np.sqrt((1 - sen) ** 2 + (1 - spe) ** 2)
    return sen, spe, acc, dist


full_sen, full_spe, full_acc, full_dist = metrics_from(np.arange(78))
opt = {k: [] for k in ('distance', 'accuracy', 'sensitivity', 'specificity')}
win_count = np.zeros(len(keys), dtype=int)
sel_boot_dist, sel_full_dist = [], []

for b in range(B):
    idx = np.concatenate([RNG.choice(pos, len(pos), replace=True),
                          RNG.choice(neg, len(neg), replace=True)])
    sen, spe, acc, dist = metrics_from(idx)
    w = int(np.argmin(dist))
    win_count[w] += 1
    # optimism: what the resample says about the winner, minus what it really is
    opt['distance'].append(dist[w] - full_dist[w])
    opt['accuracy'].append(acc[w] - full_acc[w])
    opt['sensitivity'].append(sen[w] - full_sen[w])
    opt['specificity'].append(spe[w] - full_spe[w])
    sel_boot_dist.append(dist[w])
    sel_full_dist.append(full_dist[w])

j = keys.index(SELECTED)
out = []
for name, arr in opt.items():
    a = np.array(arr)
    # a is (resampled winner - its true value); the optimism of a *reported*
    # winner is the negative of that for distance (smaller is better) and the
    # positive of it for the three metrics where larger is better
    sign = -1.0 if name == 'distance' else 1.0
    bias = sign * float(a.mean())
    reported = {'distance': full_dist[j], 'accuracy': full_acc[j],
                'sensitivity': full_sen[j], 'specificity': full_spe[j]}[name]
    corrected = reported - sign * bias
    q = sorted(sign * np.percentile(a, [2.5, 97.5]))
    out.append(dict(metric=name,
                    reported_for_Model_1=round(float(reported), 4),
                    selection_optimism=round(bias, 4),
                    optimism_lo=round(float(q[0]), 4),
                    optimism_hi=round(float(q[1]), 4),
                    bias_corrected=round(float(corrected), 4)))
opt_df = pd.DataFrame(out)
save(opt_df, '11_selection_optimism.csv')

freq = pd.DataFrame(dict(configuration=keys,
                         P_selected=np.round(win_count / B, 4),
                         distance=np.round(full_dist, 4),
                         accuracy=np.round(full_acc, 4),
                         sensitivity=np.round(full_sen, 4),
                         specificity=np.round(full_spe, 4))
                    ).sort_values('P_selected', ascending=False)
save(freq, '11_selection_frequency.csv')

# ---------------------------------------------------------------- 3. distance CIs
def dist_ci(tp, npos, tn, nneg, n_boot=20000, seed=7):
    r = np.random.default_rng(seed)
    sen = r.binomial(npos, tp / npos, n_boot) / npos
    spe = r.binomial(nneg, tn / nneg, n_boot) / nneg
    d = np.sqrt((1 - sen) ** 2 + (1 - spe) ** 2)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# Table 2 of the manuscript, verbatim: fingerprint, strategy, then
# (acc, spe, sen) for the N-nitroso scope and for the full-Ames scope.
T2 = [
 ('PubChem', 'None', 0.795, 0.000, 1.000, 0.833, 0.313, 0.968),
 ('PubChem', 'Oversampling', 0.808, 0.563, 0.871, 0.782, 0.500, 0.855),
 ('PubChem', 'Metabolites', 0.744, 0.125, 0.903, 0.782, 0.438, 0.871),
 ('PubChem', 'Metabolites + oversampling', 0.628, 0.313, 0.710, 0.833, 0.688, 0.871),
 ('PubChem', 'Analogs', 0.756, 0.875, 0.726, 0.756, 0.688, 0.774),
 ('PubChem', 'Metabolites + analogs', 0.782, 0.625, 0.823, 0.782, 0.563, 0.839),
 ('CPCA', 'None', 0.833, 0.188, 1.000, 0.859, 0.375, 0.984),
 ('CPCA', 'Oversampling', 0.808, 0.563, 0.871, 0.859, 0.500, 0.952),
 ('CPCA', 'Metabolites', 0.872, 0.500, 0.968, 0.859, 0.500, 0.952),
 ('CPCA', 'Metabolites + oversampling', 0.859, 0.500, 0.952, 0.808, 0.500, 0.887),
 ('CPCA', 'Analogs', 0.731, 0.563, 0.774, 0.756, 0.500, 0.823),
 ('CPCA', 'Metabolites + analogs', 0.821, 0.375, 0.936, 0.808, 0.375, 0.919),
 ('PubChem + CPCA', 'None', 0.821, 0.125, 1.000, 0.846, 0.313, 0.984),
 ('PubChem + CPCA', 'Oversampling', 0.795, 0.625, 0.839, 0.821, 0.500, 0.903),
 ('PubChem + CPCA', 'Metabolites', 0.808, 0.375, 0.919, 0.821, 0.500, 0.903),
 ('PubChem + CPCA', 'Metabolites + oversampling', 0.628, 0.313, 0.710, 0.795, 0.500, 0.871),
 ('PubChem + CPCA', 'Analogs', 0.769, 0.813, 0.758, 0.731, 0.625, 0.758),
 ('PubChem + CPCA', 'Metabolites + analogs', 0.680, 0.500, 0.726, 0.782, 0.500, 0.855),
]
# Table 3: fingerprint, TC threshold, then (acc, spe, sen) balanced then unbalanced
T3 = [
 ('PubChem', 0.6, 0.791, 0.677, 0.808, 0.816, 0.645, 0.841),
 ('PubChem', 0.7, 0.858, 0.677, 0.885, 0.883, 0.645, 0.918),
 ('PubChem', 0.8, 0.887, 0.645, 0.923, 0.895, 0.581, 0.942),
 ('PubChem', 0.9, 0.879, 0.581, 0.923, 0.900, 0.516, 0.957),
 ('CPCA', 0.6, 0.753, 0.548, 0.784, 0.753, 0.548, 0.784),
 ('CPCA', 0.7, 0.762, 0.581, 0.789, 0.753, 0.548, 0.784),
 ('CPCA', 0.8, 0.762, 0.581, 0.789, 0.766, 0.581, 0.793),
 ('CPCA', 0.9, 0.829, 0.419, 0.889, 0.829, 0.420, 0.889),
 ('PubChem + CPCA', 0.6, 0.795, 0.613, 0.822, 0.808, 0.613, 0.837),
 ('PubChem + CPCA', 0.7, 0.858, 0.613, 0.894, 0.875, 0.613, 0.914),
 ('PubChem + CPCA', 0.8, 0.891, 0.581, 0.938, 0.887, 0.548, 0.938),
 ('PubChem + CPCA', 0.9, 0.883, 0.581, 0.928, 0.887, 0.452, 0.952),
]

ci_rows = []
for fp, st, a1, p1, s1, a2, p2, s2 in T2:
    for scope, spe, sen in (('N-nitroso subset', p1, s1), ('full Ames dataset', p2, s2)):
        tp, tn = int(round(sen * 62)), int(round(spe * 16))
        d = float(np.sqrt((1 - tp / 62) ** 2 + (1 - tn / 16) ** 2))
        lo, hi = dist_ci(tp, 62, tn, 16)
        ci_rows.append(dict(table='Table 2', fingerprint=fp, configuration=st, scope=scope,
                            n_pos=62, n_neg=16, TP=tp, TN=tn,
                            sensitivity=round(tp / 62, 4), specificity=round(tn / 16, 4),
                            distance=round(d, 4), dist_lo=round(lo, 4), dist_hi=round(hi, 4)))
for fp, tc, a1, p1, s1, a2, p2, s2 in T3:
    for scope, spe, sen in (('balanced (oversampled)', p1, s1), ('unbalanced', p2, s2)):
        tp, tn = int(round(sen * 208)), int(round(spe * 31))
        d = float(np.sqrt((1 - tp / 208) ** 2 + (1 - tn / 31) ** 2))
        lo, hi = dist_ci(tp, 208, tn, 31)
        ci_rows.append(dict(table='Table 3', fingerprint=fp, configuration='TC %.1f' % tc,
                            scope=scope, n_pos=208, n_neg=31, TP=tp, TN=tn,
                            sensitivity=round(tp / 208, 4), specificity=round(tn / 31, 4),
                            distance=round(d, 4), dist_lo=round(lo, 4), dist_hi=round(hi, 4)))
ci = pd.DataFrame(ci_rows)
save(ci, '11_distance_intervals.csv')

# how many configurations cannot be told apart from the selected one
for tab, sel_key in (('Table 2', ('PubChem', 'Analogs', 'N-nitroso subset')),
                     ('Table 3', ('PubChem', 'TC 0.7', 'balanced (oversampled)'))):
    sub = ci[ci.table == tab]
    row = sub[(sub.fingerprint == sel_key[0]) & (sub.configuration == sel_key[1]) &
              (sub.scope == sel_key[2])].iloc[0]
    overlap = sub[(sub.dist_lo <= row.dist_hi) & (sub.dist_hi >= row.dist_lo)]
    print('\n%s: selected Dist %.3f (95%% CI %.3f-%.3f); %d of %d configurations '
          'have overlapping intervals'
          % (tab, row.distance, row.dist_lo, row.dist_hi, len(overlap), len(sub)))

pd.set_option('display.width', 200)
print('\n== selection optimism, %d bootstrap resamples ==' % B)
print(opt_df.to_string(index=False))
print('\n== how often each configuration would have been selected (top 8) ==')
print(freq.head(8).to_string(index=False))
print('\nModel 1 was selected in %.1f%% of resamples'
      % (100 * freq[freq.configuration == SELECTED].P_selected.iloc[0]))

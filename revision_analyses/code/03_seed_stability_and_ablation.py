# -*- coding: utf-8 -*-
"""Seed stability, fingerprint ablation and non-model baselines.

The published training scripts do not set random_state, so every fit is a draw
from a distribution.  Here each headline configuration is refitted 50 times at
the max_depth selected by the original two-fold cross-validation, and the spread
of test-set performance is reported.  Running the three fingerprint encodings
side by side is at the same time an encoding ablation: it shows
how much of the performance is carried by the CPCA-derived features versus the
PubChem structural fingerprint.

Two rule-based baselines are evaluated on the same test sets:
  * substructure alert - every N-nitroso compound called positive
  * CPCA rule          - positive if the CPCA acceptable intake is below
                         1,500 ng/day, i.e. the rule used to pseudo-label analogs

Outputs
  03_seed_stability.csv   50 refits per configuration, mean / SD / min / max
  03_baselines.csv        rule-based baselines with 95% Wilson intervals
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from common import (M1_DATA, M2_DATA, AMES, PUBCHEM, CPCA, TEST,
                    metrics_block, wilson, save)

N_SEEDS = 50
ENCODINGS = {'PubChem (881 bits)': PUBCHEM,
             'CPCA (22 bits)': CPCA,
             'PubChem + CPCA (903 bits)': CPCA + PUBCHEM}
# max_depth selected by the original two-fold CV, read from the RF-Log files
DEPTH_M1 = {'PubChem (881 bits)': 4, 'CPCA (22 bits)': 7, 'PubChem + CPCA (903 bits)': 6}
# from Proj-2/'Training QSAR model with only analogs-Oversampling' RF-Log files
DEPTH_M2 = {'PubChem (881 bits)': 22, 'CPCA (22 bits)': 11, 'PubChem + CPCA (903 bits)': 30}

rows = []


def run(tag, Xtr, ytr, Xte, yte, depth, oversample):
    acc, sen, spe, dist = [], [], [], []
    for s in range(N_SEEDS):
        rng = np.random.default_rng(s)
        X, y = Xtr, ytr
        if oversample:
            neg = np.where(y == 0)[0]; pos = np.where(y == 1)[0]
            take = rng.choice(neg, len(pos), replace=True)
            idx = np.concatenate([pos, take])
            X, y = Xtr[idx], ytr[idx]
        clf = RandomForestClassifier(max_depth=depth, n_estimators=100,
                                     criterion='gini', n_jobs=-1, random_state=s)
        clf.fit(X, y)
        m = metrics_block(yte, clf.predict(Xte))
        acc.append(m['accuracy']); sen.append(m['sensitivity'])
        spe.append(m['specificity']); dist.append(m['distance'])
    out = dict(configuration=tag, max_depth=depth, n_refits=N_SEEDS,
               n_train=len(ytr), n_test=len(yte))
    for name, v in (('accuracy', acc), ('sensitivity', sen), ('specificity', spe),
                    ('distance', dist)):
        v = np.array(v)
        out['%s_mean' % name] = round(float(v.mean()), 4)
        out['%s_sd' % name] = round(float(v.std(ddof=1)), 4)
        out['%s_min' % name] = round(float(v.min()), 4)
        out['%s_max' % name] = round(float(v.max()), 4)
    rows.append(out)
    print('  %-46s acc %.3f+-%.3f  sen %.3f+-%.3f  spe %.3f+-%.3f'
          % (tag, out['accuracy_mean'], out['accuracy_sd'], out['sensitivity_mean'],
             out['sensitivity_sd'], out['specificity_mean'], out['specificity_sd']))


# ---------------------------------------------------------------- Model 1 family
d1 = pd.read_csv(M1_DATA, low_memory=False)
d1 = d1[d1['Nitro'] == 1].reset_index(drop=True)
tr1, te1 = d1[d1['Fold'] != TEST], d1[d1['Fold'] == TEST]
print("Model 1 family (nitrosamine subset + analogs TC 0.65), test n=%d" % len(te1))
for tag, fp in ENCODINGS.items():
    run('Model 1 dataset / ' + tag, tr1[fp].to_numpy(), tr1['Ames result'].to_numpy(),
        te1[fp].to_numpy(), te1['Ames result'].to_numpy(), DEPTH_M1[tag], oversample=False)

# ---------------------------------------------------------------- Model 2 family
d2 = pd.read_csv(M2_DATA, low_memory=False)
tr2 = d2[d2['Source'] == 'Psuedo']
ames = pd.read_csv(AMES, low_memory=False)
te2 = ames[ames['Nitro'] == 1].reset_index(drop=True)
print("Model 2 family (analog-only TC 0.7, oversampled), test n=%d" % len(te2))
for tag, fp in ENCODINGS.items():
    run('Model 2 dataset / ' + tag, tr2[fp].to_numpy(), tr2['Ames result'].to_numpy(),
        te2[fp].to_numpy(), te2['Ames result'].to_numpy(), DEPTH_M2[tag], oversample=True)

save(pd.DataFrame(rows), '03_seed_stability.csv')

# ---------------------------------------------------------------- baselines
base = []
for label, te in (('78 held-out N-nitroso compounds', te1),
                  ('all 239 Ames-tested N-nitroso compounds', te2)):
    y = te['Ames result'].to_numpy().astype(int)
    r = metrics_block(y, np.ones_like(y), 'substructure alert (all positive) | %s' % label)
    base.append(r)
    cpca_pred = (te['FDA_Category'].to_numpy() < 1500).astype(int)
    r = metrics_block(y, cpca_pred, 'CPCA rule (AI < 1500 ng/day = positive) | %s' % label)
    base.append(r)
save(pd.DataFrame(base), '03_baselines.csv')

pd.set_option('display.width', 220)
print('\n== baselines ==')
print(pd.DataFrame(base)[['label', 'n', 'TP', 'FN', 'TN', 'FP', 'accuracy', 'acc_lo', 'acc_hi',
                          'sensitivity', 'specificity', 'spe_lo', 'spe_hi',
                          'distance']].to_string(index=False))

# -*- coding: utf-8 -*-
"""What does the label noise in the analog negatives actually cost?

Analogs inherit a provisional label from the CPCA acceptable-intake rule: below
1,500 ng/day provisionally positive, at or above it provisionally negative.
Among Ames-tested compounds that rule calls negative, 73% are in fact
Ames-positive.  The similarity filter reduces that, and by different amounts for
the two models, because they use different thresholds - 0.65 for Model 1's
analog augmentation, 0.70 for Model 2's analog-only training set.  Part A
reports the residual rate at every threshold in the study, with denominators.

Part B measures the consequence instead of asserting it.  A fraction f of the
provisional negatives in the training set is flipped to positive at random -
that is, extra noise of exactly the kind already present is injected - and the
model refitted.  How steeply specificity falls with f says how much of the
reported specificity the existing noise is likely to have already cost, and in
which direction the estimate is biased.  Ten refits per level.

Outputs
  13_label_noise_by_threshold.csv
  13_label_noise_sensitivity.csv
"""
import warnings; warnings.filterwarnings('ignore')
import os
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from common import (STUDY, M1_DATA, M2_DATA, AMES, PUBCHEM, ALLFP, TEST,
                    tanimoto_matrix, metrics_block, wilson, save)

N_REFIT = 10
FRACTIONS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

ames = pd.read_csv(AMES, low_memory=False)
nitro = ames[ames['Nitro'] == 1].reset_index(drop=True)

# ---------------------------------------------------------------- A. by threshold
# CPCA would call a compound negative when its acceptable intake is >= 1500;
# among Ames-tested N-nitroso compounds we know the truth.
cpca_neg = nitro[nitro['FDA_Category'] >= 1500]
rows = [dict(filter='none (all CPCA-negative Ames-tested N-nitroso compounds)',
             applies_to='-', n_CPCA_negative=len(cpca_neg),
             n_actually_Ames_positive=int((cpca_neg['Ames result'] == 1).sum()))]

# The analog search is class-matched: a provisional negative is kept only if it
# is similar enough to an Ames-NEGATIVE training nitrosamine.  The reference set
# has to be the same one, or the filter being audited is not the study's filter.
train_neg = nitro[(nitro['Fold'] != TEST) & (nitro['Ames result'] == 0)]
TC = tanimoto_matrix(cpca_neg[ALLFP].to_numpy(), train_neg[ALLFP].to_numpy())
# a CPCA-negative compound is its own nearest neighbour when it sits in the pool
same = cpca_neg.index.isin(train_neg.index)
best = np.sort(TC, axis=1)[:, ::-1]
nn = np.where(same, best[:, 1], best[:, 0])

APPLIES = {0.65: "Model 1's analog augmentation", 0.70: "Model 2's analog training set"}
for t in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
    sel = cpca_neg[nn >= t]
    rows.append(dict(filter='TC >= %.2f to an Ames-negative training nitrosamine' % t,
                     applies_to=APPLIES.get(round(t, 2), '-'),
                     n_CPCA_negative=len(sel),
                     n_actually_Ames_positive=int((sel['Ames result'] == 1).sum())))
for r in rows:
    p, lo, hi = wilson(r['n_actually_Ames_positive'], r['n_CPCA_negative'])
    r['noise_rate'] = round(p, 4) if r['n_CPCA_negative'] else float('nan')
    r['lo'] = round(lo, 4) if r['n_CPCA_negative'] else float('nan')
    r['hi'] = round(hi, 4) if r['n_CPCA_negative'] else float('nan')
noise = pd.DataFrame(rows)
save(noise, '13_label_noise_by_threshold.csv')
pd.set_option('display.width', 220)
print('== residual label noise in the provisional negatives ==')
print(noise.to_string(index=False))

# ---------------------------------------------------------------- B. consequence
def oversample(X, y, rng):
    neg, pos = np.where(y == 0)[0], np.where(y == 1)[0]
    minority, majority = (neg, pos) if len(neg) < len(pos) else (pos, neg)
    take = rng.choice(minority, len(majority), replace=True)
    idx = np.concatenate([majority, take])
    return X[idx], y[idx]


d1 = pd.read_csv(M1_DATA, low_memory=False)
d1 = d1[d1['Nitro'] == 1].reset_index(drop=True)
tr1, te1 = d1[d1['Fold'] != TEST], d1[d1['Fold'] == TEST]
# provisional rows are the analogs; experimental rows keep their Ames label
prov1 = (tr1['Source'].astype(str) == 'Psuedo').to_numpy() if 'Source' in tr1 else None
if prov1 is None or prov1.sum() == 0:
    prov1 = ~tr1['CID'].isin(nitro['CID']).to_numpy()

d2 = pd.read_csv(M2_DATA, low_memory=False)
tr2 = d2[d2['Source'] == 'Psuedo']
te2 = nitro
prov2 = np.ones(len(tr2), dtype=bool)

CASES = [('Model 1', 4, tr1[PUBCHEM].to_numpy(), tr1['Ames result'].to_numpy().astype(int),
          prov1, te1[PUBCHEM].to_numpy(), te1['Ames result'].to_numpy().astype(int), False),
         ('Model 2', 22, tr2[PUBCHEM].to_numpy(), tr2['Ames result'].to_numpy().astype(int),
          prov2, te2[PUBCHEM].to_numpy(), te2['Ames result'].to_numpy().astype(int), True)]

out = []
for name, depth, Xtr, ytr, prov, Xte, yte, over in CASES:
    cand = np.where(prov & (ytr == 0))[0]
    print('\n%s: %d provisional negatives available to corrupt (of %d training rows)'
          % (name, len(cand), len(ytr)))
    for f in FRACTIONS:
        acc, sen, spe = [], [], []
        for s in range(N_REFIT):
            rng = np.random.default_rng(1000 + s)
            y = ytr.copy()
            if f > 0 and len(cand):
                flip = rng.choice(cand, int(round(f * len(cand))), replace=False)
                y[flip] = 1
            X, yy = (oversample(Xtr, y, rng) if over else (Xtr, y))
            clf = RandomForestClassifier(max_depth=depth, n_estimators=100,
                                         n_jobs=-1, random_state=s)
            clf.fit(X, yy)
            m = metrics_block(yte, clf.predict(Xte))
            acc.append(m['accuracy']); sen.append(m['sensitivity']); spe.append(m['specificity'])
        r = dict(model=name, extra_noise_injected=f,
                 n_provisional_negatives=len(cand),
                 n_relabelled=int(round(f * len(cand))), n_refits=N_REFIT)
        for k, a in (('accuracy', acc), ('sensitivity', sen), ('specificity', spe)):
            a = np.array(a)
            r[k + '_mean'] = round(float(a.mean()), 4)
            r[k + '_sd'] = round(float(a.std(ddof=1)), 4)
        out.append(r)
        print('   +%.0f%% noise  acc %.3f  sen %.3f  spe %.3f'
              % (100 * f, r['accuracy_mean'], r['sensitivity_mean'], r['specificity_mean']))

sens = pd.DataFrame(out)
save(sens, '13_label_noise_sensitivity.csv')

print('\n== slope of specificity against injected noise ==')
for name in ('Model 1', 'Model 2'):
    s = sens[sens.model == name]
    b = np.polyfit(s.extra_noise_injected, s.specificity_mean, 1)
    print('  %-8s d(specificity)/d(noise fraction) = %+.3f   '
          '(specificity falls %.3f per 10 percentage points of extra noise)'
          % (name, b[0], -b[0] / 10))

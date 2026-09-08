# -*- coding: utf-8 -*-
"""What does LIME say about the compounds the model gets wrong?

The attribution tables in the Supplementary Material show only compounds a model
classified correctly, so they describe how the models succeed and not how they
fail.  For a triage tool the false negatives are the safety-critical class, so
the same procedure is run here on Model 1's errors on the held-out set and the
two key deactivating bits are read off.

The question is narrow and answerable: when the model calls an Ames-positive
compound negative, do the same two bits that carry the deactivating signal in
the correct calls appear again with the same sign?  If they do, the attributions
are describing a consistent - and here wrong - reading of the structure, and the
attribution pattern cannot be used to tell a reliable call from an unreliable
one.

Outputs
  14_lime_failure_modes.csv        per-compound coefficients, correct vs error
  14_lime_failure_summary.csv      grouped means
"""
import warnings; warnings.filterwarnings('ignore')
import os, joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from common import M1_DATA, PUBCHEM, M1_PKL, TEST, save

N_PERTURB, N_SEEDS = 100000, 3
KEY_BITS = [351, 582]
MAX_PER_GROUP = 6


def lime_once(base, clf, seed):
    rng = np.random.default_rng(seed)
    X = np.repeat(base.reshape(1, -1), N_PERTURB, axis=0)
    for i in range(1, N_PERTURB):
        k = rng.integers(1, len(base) // 2)
        X[i, rng.choice(len(base), k, replace=False)] ^= 1
    A = X.sum(1); B = base.sum(); C = (X * base).sum(1)
    tc = C / (A + B - C)
    pred = clf.predict(X)
    if len(np.unique(pred)) < 2:
        return None
    lr = LogisticRegression(random_state=0).fit(X.astype(np.float32), pred, sample_weight=tc)
    return lr.coef_.flatten()


clf = joblib.load(M1_PKL)
d = pd.read_csv(M1_DATA, low_memory=False)
te = d[(d['Fold'] == TEST) & (d['Nitro'] == 1)].reset_index(drop=True)
X = te[PUBCHEM].to_numpy()
y = te['Ames result'].to_numpy().astype(int)
p = clf.predict(X).astype(int)

groups = {
    'false negative (Ames-positive, called negative)': np.where((y == 1) & (p == 0))[0],
    'true positive (Ames-positive, called positive)': np.where((y == 1) & (p == 1))[0],
    'false positive (Ames-negative, called positive)': np.where((y == 0) & (p == 1))[0],
    'true negative (Ames-negative, called negative)': np.where((y == 0) & (p == 0))[0],
}
print('held-out confusion: ' + ', '.join('%s %d' % (k.split(' (')[0], len(v))
                                         for k, v in groups.items()))

rng = np.random.default_rng(0)
rows = []
for label, idx in groups.items():
    take = idx if len(idx) <= MAX_PER_GROUP else rng.choice(idx, MAX_PER_GROUP, replace=False)
    for i in sorted(take):
        base = X[i].astype(np.int8)
        C = [c for c in (lime_once(base, clf, s) for s in range(N_SEEDS)) if c is not None]
        if not C:
            print('  CID %s: degenerate neighbourhood, skipped' % te.loc[i, 'CID'])
            continue
        C = np.vstack(C)
        rec = dict(group=label, CID=te.loc[i, 'CID'], Ames_result=int(y[i]),
                   predicted=int(p[i]), n_seeds=len(C))
        for b in KEY_BITS:
            rec['FP%d_mean' % b] = round(float(C[:, b].mean()), 4)
            rec['FP%d_sd' % b] = round(float(C[:, b].std(ddof=1)), 4)
            rec['FP%d_bit_set' % b] = int(base[b])
        # is the strongest deactivating bit shared with the correct calls?
        rec['top10_deactivating'] = ' '.join(str(int(v)) for v in np.argsort(C.mean(0))[:10])
        rows.append(rec)
        print('  %-48s CID %-10s FP351 %+.3f  FP582 %+.3f'
              % (label, rec['CID'], rec['FP351_mean'], rec['FP582_mean']))

det = pd.DataFrame(rows)
save(det, '14_lime_failure_modes.csv')

summ = (det.groupby('group')
           .agg(n=('CID', 'size'),
                FP351_mean=('FP351_mean', 'mean'),
                FP351_negative_fraction=('FP351_mean', lambda s: float((s < 0).mean())),
                FP582_mean=('FP582_mean', 'mean'),
                FP582_negative_fraction=('FP582_mean', lambda s: float((s < 0).mean())))
           .round(4).reset_index())
save(summ, '14_lime_failure_summary.csv')
pd.set_option('display.width', 220)
print('\n== the two deactivating bits, by outcome group ==')
print(summ.to_string(index=False))

# how much of the top-10 deactivating set is shared between a false negative and
# the true negatives - i.e. does the explanation look different when it is wrong?
tn = det[det.group.str.startswith('true negative')]
fn = det[det.group.str.startswith('false negative')]
if len(tn) and len(fn):
    tn_sets = [set(r.split()) for r in tn.top10_deactivating]
    fn_sets = [set(r.split()) for r in fn.top10_deactivating]
    within = np.mean([len(a & b) / len(a | b) for i, a in enumerate(tn_sets)
                      for b in tn_sets[i + 1:]]) if len(tn_sets) > 1 else float('nan')
    across = np.mean([len(a & b) / len(a | b) for a in fn_sets for b in tn_sets])
    print('\ntop-10 deactivating overlap (Jaccard): within true negatives %.3f, '
          'false negative vs true negative %.3f' % (within, across))

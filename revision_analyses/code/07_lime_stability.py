# -*- coding: utf-8 -*-
"""Stability of the LIME explanations across random seeds.

The published Analyze_LIME.py seeds numpy once for the whole run, so a single
compound's explanation depends on where in the loop it falls.  Here the same
procedure - 100,000 fingerprint perturbations, each flipping 1 to 440 randomly
chosen bits, Tanimoto-weighted logistic regression - is repeated with N_SEEDS
independent seeds per compound and model, and the spread of the coefficients is
reported.

Outputs
  07_lime_stability_features.csv   per-compound, per-model: SD of the two
                                   features quoted in the Supplementary Text,
                                   sign-agreement rate, top-10 overlap and the
                                   mean Spearman correlation between seeds
  07_lime_stability_detail.csv     every coefficient of every seed for the
                                   worked example, for inspection
"""
import warnings; warnings.filterwarnings('ignore')
import os, itertools, joblib, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from common import STUDY, PUBCHEM, M1_PKL, M2_PKL, save

N_SEEDS, N_PERTURB = 10, 100000
KEY_BITS = [351, 582]                       # the two bits worked through in the SI
COMPOUNDS = [20614, 151881, 150676]     # worked example + two other Ames-negatives

neg = pd.read_csv(os.path.join(STUDY, '4.Analyze', 'NitroNeg.csv'), low_memory=False)


def lime_once(base, clf, seed):
    rng = np.random.default_rng(seed)
    X = np.repeat(base.reshape(1, -1), N_PERTURB, axis=0)
    for i in range(1, N_PERTURB):
        k = rng.integers(1, len(base) // 2)
        X[i, rng.choice(len(base), k, replace=False)] ^= 1
    A = X.sum(1); B = base.sum(); C = (X * base).sum(1)
    tc = C / (A + B - C)
    pred = clf.predict(X)
    if len(np.unique(pred)) < 2:            # degenerate neighbourhood
        return None
    lr = LogisticRegression(random_state=0).fit(X.astype(np.float32), pred, sample_weight=tc)
    return lr.coef_.flatten()


rows, detail = [], []
for pkl, mtag in ((M1_PKL, 'Model 1'), (M2_PKL, 'Model 2')):
    clf = joblib.load(pkl)
    for cid in COMPOUNDS:
        sel = neg[neg['CID'] == cid]
        if not len(sel):
            print('  skip CID %s (not in NitroNeg.csv)' % cid); continue
        base = sel.iloc[0][PUBCHEM].to_numpy().astype(np.int8)
        C = [c for c in (lime_once(base, clf, s) for s in range(N_SEEDS)) if c is not None]
        if len(C) < 2:
            print('  %s CID %s: neighbourhood degenerate, skipped' % (mtag, cid)); continue
        C = np.vstack(C)
        rho = np.mean([spearmanr(C[i], C[j]).statistic
                       for i, j in itertools.combinations(range(len(C)), 2)])
        tops = [set(np.argsort(c)[:10]) for c in C]      # 10 most negative (deactivating)
        jac = np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(tops, 2)])
        rec = dict(model=mtag, CID=cid, n_seeds=len(C), n_perturbations=N_PERTURB,
                   mean_spearman_between_seeds=round(float(rho), 4),
                   top10_deactivating_jaccard=round(float(jac), 4))
        for b in KEY_BITS:
            rec['FP%d_mean' % b] = round(float(C[:, b].mean()), 4)
            rec['FP%d_sd' % b] = round(float(C[:, b].std(ddof=1)), 4)
            rec['FP%d_sign_agreement' % b] = round(float(max((C[:, b] > 0).mean(),
                                                             (C[:, b] < 0).mean())), 4)
        rows.append(rec)
        print('  %-8s CID %-8s rho %.3f  top10 Jaccard %.3f  FP351 %.3f+-%.3f'
              % (mtag, cid, rho, jac, rec['FP351_mean'], rec['FP351_sd']))
        if cid == 20614:
            for s in range(len(C)):
                detail.append(dict(model=mtag, CID=cid, seed=s,
                                   **{'FP%d' % b: round(float(C[s, b]), 6) for b in KEY_BITS}))

save(pd.DataFrame(rows), '07_lime_stability_features.csv')
save(pd.DataFrame(detail), '07_lime_stability_detail.csv')
pd.set_option('display.width', 220)
print('\n', pd.DataFrame(rows).to_string(index=False))

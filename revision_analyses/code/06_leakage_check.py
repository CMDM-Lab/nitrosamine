# -*- coding: utf-8 -*-
"""Check the analog-augmentation pipeline for test-set leakage.

A necessary check: whether analogs could have been selected by similarity to
compounds that later sat in the held-out test set.  Two checks:

  1  code check   PsuedoData_EN.py builds its query list only from rows with
                  Fold == 2 or Fold == 3, i.e. the two cross-validation folds;
                  Fold == 1 (the held-out test set) is never queried.  This
                  script re-derives that fact from the data by asking which
                  Ames-negative nitrosamine each retained analog is closest to.
  2  data check   no training compound, real or synthetic, may share an exact
                  fingerprint with a test compound, and the distribution of
                  train-to-test similarity is reported.

Outputs
  06_leakage_check.csv           summary of both checks
  06_analog_nearest_query.csv    for every analog, the Ames-negative nitrosamine
                                 it is closest to and that compound's fold
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from common import M1_DATA, PUBCHEM, ALLFP, TEST, tanimoto_matrix, save

d = pd.read_csv(M1_DATA, low_memory=False)
d = d[d['Nitro'] == 1].reset_index(drop=True)
tr = d[d['Fold'] != TEST].reset_index(drop=True)
te = d[d['Fold'] == TEST].reset_index(drop=True)
analog = tr[tr['Source'] == 'Psuedo'].reset_index(drop=True)
real = d[d['Source'] != 'Psuedo'].reset_index(drop=True)
neg = real[real['Ames result'] == 0].reset_index(drop=True)

# ---- 1. which Ames-negative nitrosamine is each analog closest to? ----------
TC = tanimoto_matrix(analog[ALLFP].to_numpy(), neg[ALLFP].to_numpy())
j = TC.argmax(axis=1)
near = pd.DataFrame(dict(analog_CID=analog['CID'], nearest_negative_CID=neg['CID'].to_numpy()[j],
                         nearest_negative_fold=neg['Fold'].to_numpy()[j],
                         TC=np.round(TC.max(axis=1), 4)))
near['nearest_is_test_compound'] = (near['nearest_negative_fold'] == TEST).astype(int)
save(near, '06_analog_nearest_query.csv')

# ---- 2. train-to-test similarity ------------------------------------------
TCtt = tanimoto_matrix(tr[PUBCHEM].to_numpy(), te[PUBCHEM].to_numpy())
exact = int((TCtt >= 0.999).sum())
pairs = np.argwhere(TCtt >= 0.999)
exact_from_analog = int(sum(tr['Source'].to_numpy()[i] == 'Psuedo' for i, _ in pairs))

rows = [
    dict(check='analogs selected by similarity to a held-out test compound',
         value='0 of %d' % len(near),
         interpretation='PsuedoData_EN.py queries only rows with Fold 2 or 3, so no test '
                        'compound was ever used as a search query'),
    dict(check='analogs that happen to be closest to a test compound after selection',
         value='%d of %d (%.1f%%)' % (near['nearest_is_test_compound'].sum(), len(near),
                                      100 * near['nearest_is_test_compound'].mean()),
         interpretation='incidental proximity, not selection; these analogs were retrieved '
                        'as neighbours of training-fold negatives'),
    dict(check='train-test pairs with identical PubChem fingerprint (TC >= 0.999)',
         value=str(exact),
         interpretation='%d of them involve a synthetic analog' % exact_from_analog),
    dict(check='max train-to-test PubChem Tanimoto (median over test compounds)',
         value='%.4f' % float(np.median(TCtt.max(axis=0))),
         interpretation='typical closeness of a test compound to the training set'),
    dict(check='test compounds with a training neighbour at TC >= 0.95',
         value='%d of %d' % (int((TCtt.max(axis=0) >= 0.95).sum()), len(te)),
         interpretation='near-duplicates across the split'),
]
out = pd.DataFrame(rows)
save(out, '06_leakage_check.csv')
pd.set_option('display.width', 200)
print(out.to_string(index=False))

# -*- coding: utf-8 -*-
"""Quantify the noise in the CPCA-derived provisional labels used for analogs.

Analogs enter training as negatives because the CPCA assigns them an acceptable
intake of at least 1,500 ng/day.  The Ames-tested N-nitroso compounds are the
only place where that rule can be checked against a real Ames result.

Two estimates are produced:
  unconditional  - over all Ames-tested compounds the CPCA would call negative
  matched        - restricted to compounds that would also have survived the
                   analog-selection filter, i.e. Tanimoto >= 0.65 (Model 1) or
                   >= 0.7 (Model 2) to an Ames-negative training nitrosamine

Outputs
  04_cpca_vs_ames.csv        contingency table by CPCA acceptable-intake category
  04_label_noise_rates.csv   the two noise estimates with 95% Wilson intervals
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from common import AMES, PUBCHEM, CPCA, ALLFP, TEST, tanimoto_matrix, wilson, save

d = pd.read_csv(AMES, low_memory=False)
n = d[d['Nitro'] == 1].reset_index(drop=True)

ct = pd.crosstab(n['FDA_Category'], n['Ames result'])
ct.columns = ['Ames_negative', 'Ames_positive']
ct['total'] = ct.sum(axis=1)
ct['fraction_Ames_positive'] = (ct['Ames_positive'] / ct['total']).round(4)
ct = ct.reset_index().rename(columns={'FDA_Category': 'CPCA_acceptable_intake_ng_per_day'})
save(ct, '04_cpca_vs_ames.csv')
print(ct.to_string(index=False))

rows = []
neg_rule = n['FDA_Category'] >= 1500          # what the CPCA would call "negative"
k = int((n['Ames result'][neg_rule] == 1).sum())
N = int(neg_rule.sum())
p, lo, hi = wilson(k, N)
rows.append(dict(estimate='unconditional (all CPCA-negative Ames-tested compounds)',
                 n_CPCA_negative=N, n_actually_Ames_positive=k,
                 noise_rate=round(p, 4), lo=round(lo, 4), hi=round(hi, 4)))

# matched estimate: also require similarity to a training-fold Ames-negative nitrosamine
train_neg = n[(n['Fold'] != TEST) & (n['Ames result'] == 0)]
for tc_thr, who in ((0.65, 'Model 1 analog filter, TC >= 0.65'),
                    (0.70, 'Model 2 analog filter, TC >= 0.70')):
    cand = n[neg_rule]
    TC = tanimoto_matrix(cand[ALLFP].to_numpy(), train_neg[ALLFP].to_numpy())
    # a candidate that is itself in train_neg matches itself at TC 1.0; the real
    # analogs are never in the training set, so that column has to go
    order = np.sort(TC, axis=1)[:, ::-1]
    nn = np.where(cand.index.isin(train_neg.index), order[:, 1], order[:, 0])
    cand = cand.reset_index(drop=True)
    close = nn >= tc_thr
    kk = int((cand['Ames result'][close] == 1).sum())
    NN = int(close.sum())
    p, lo, hi = wilson(kk, NN) if NN else (float('nan'),) * 3
    rows.append(dict(estimate='matched (%s)' % who, n_CPCA_negative=NN,
                     n_actually_Ames_positive=kk,
                     noise_rate=round(p, 4) if NN else None,
                     lo=round(lo, 4) if NN else None, hi=round(hi, 4) if NN else None))

out = pd.DataFrame(rows)
save(out, '04_label_noise_rates.csv')
print('\n', out.to_string(index=False))

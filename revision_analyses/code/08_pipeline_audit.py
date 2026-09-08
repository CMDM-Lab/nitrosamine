# -*- coding: utf-8 -*-
"""Audit of the analog-selection filter in 2.process/Balance/AnalogsData/PsuedoData_EN.py.

The two filtering lines read

    Amp_List_2_F = np.delete(Amp_List_2, np.where(Amp_List_2_TC < TC_TH))
    Amp_List_3_F = np.delete(Amp_List_3, np.where(Amp_List_2_TC < TC_TH))
                                                  ^^^^^^^^^^^^^^

so the fold-2 analog list is filtered using the fold-1 similarity vector.  The
positions removed from fold 2 are therefore chosen by fold-1 similarities, and
fold-2 analogs whose own similarity falls below the threshold are retained.
This script reproduces the selection with and without that substitution,
quantifies the difference, and refits Model 1 on the corrected analog set.

Outputs
  08_pipeline_audit.csv               analog counts as shipped vs corrected
  08_pipeline_audit_model1.csv        Model 1 refitted on both analog sets
"""
import warnings; warnings.filterwarnings('ignore')
import os, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from common import STUDY, ALLFP, PUBCHEM, TEST, tanimoto_matrix, metrics_block, save

TC_TH = 0.65                      # the threshold behind Model 1
BAL = os.path.join(STUDY, '2.process', 'Balance', 'AnalogsData')
D1 = pd.read_csv(os.path.join(BAL, 'Data_N.csv'), low_memory=False)
D2 = pd.read_csv(os.path.join(BAL, 'PsuedoData.csv'), low_memory=False)

# de-duplicate the pseudo pool against the real N-nitroso compounds, as the script does
key1 = {bytes(r) for r in D1.loc[D1['Nitro'] == 1, ALLFP].to_numpy().astype(np.uint8)}
keep = [i for i, r in enumerate(D2[ALLFP].to_numpy().astype(np.uint8)) if bytes(r) not in key1]
print('pseudo pool %d -> %d after removing fingerprints identical to a real nitrosamine'
      % (len(D2), len(keep)))
D2 = D2.iloc[keep].reset_index(drop=True)
pool = D2[D2['Label'] == 0].reset_index(drop=True)          # CPCA-negative pseudo compounds
POOL = pool[ALLFP].to_numpy()

queries = D1[(D1['Nitro'] == 1) & (D1['Ames result'] == 0) & (D1['Fold'] != TEST)]
lists, tcs = {2: [], 3: []}, {2: [], 3: []}
for _, q in queries.iterrows():
    tc = tanimoto_matrix(q[ALLFP].to_numpy().reshape(1, -1), POOL)[0]
    order = np.argsort(tc)[::-1][:15]
    f = int(q['Fold'])
    lists[f].append(order); tcs[f].append(tc[order])
A2 = np.concatenate(lists[2]); A2_TC = np.concatenate(tcs[2])
A3 = np.concatenate(lists[3]); A3_TC = np.concatenate(tcs[3])

as_shipped_2 = np.delete(A2, np.where(A2_TC < TC_TH))
as_shipped_3 = np.delete(A3, np.where(A2_TC < TC_TH))       # the line as written
corrected_2 = np.delete(A2, np.where(A2_TC < TC_TH))
corrected_3 = np.delete(A3, np.where(A3_TC < TC_TH))

rows = [dict(fold=1, variant='as shipped', n=len(as_shipped_2)),
        dict(fold=1, variant='corrected', n=len(corrected_2)),
        dict(fold=2, variant='as shipped', n=len(as_shipped_3)),
        dict(fold=2, variant='corrected', n=len(corrected_3)),
        dict(fold=2, variant='below-threshold analogs wrongly retained',
             n=int((A3_TC[np.isin(np.arange(len(A3)), np.where(np.isin(A3, as_shipped_3))[0])]
                    < TC_TH).sum()))]
audit = pd.DataFrame(rows)
save(audit, '08_pipeline_audit.csv')
print(audit.to_string(index=False))
print('log file records fold 1 = 111, fold 2 = 96 analogs at TC 0.65')


def build(idx2, idx3):
    real = D1[D1['Nitro'] == 1].copy()
    add = []
    for idx, fold in ((idx2, 2), (idx3, 3)):
        sub = pool.iloc[np.unique(idx)].copy()
        sub = sub.rename(columns={'Label': 'Ames result'})
        sub['Fold'] = fold
        sub['Nitro'] = 1
        sub['Source'] = 'Psuedo'
        add.append(sub)
    return pd.concat([real] + add, ignore_index=True)


res = []
for name, (i2, i3) in (('as shipped', (as_shipped_2, as_shipped_3)),
                       ('corrected', (corrected_2, corrected_3))):
    D = build(i2, i3)
    tr, te = D[D['Fold'] != TEST], D[D['Fold'] == TEST]
    acc, sen, spe = [], [], []
    for s in range(25):
        clf = RandomForestClassifier(max_depth=4, n_estimators=100, criterion='gini',
                                     n_jobs=-1, random_state=s)
        clf.fit(tr[PUBCHEM], tr['Ames result'])
        m = metrics_block(te['Ames result'], clf.predict(te[PUBCHEM]))
        acc.append(m['accuracy']); sen.append(m['sensitivity']); spe.append(m['specificity'])
    res.append(dict(analog_set=name, n_train=len(tr), n_analogs=int((tr['Source'] == 'Psuedo').sum()),
                    n_refits=25,
                    accuracy_mean=round(float(np.mean(acc)), 4), accuracy_sd=round(float(np.std(acc, ddof=1)), 4),
                    sensitivity_mean=round(float(np.mean(sen)), 4), sensitivity_sd=round(float(np.std(sen, ddof=1)), 4),
                    specificity_mean=round(float(np.mean(spe)), 4), specificity_sd=round(float(np.std(spe, ddof=1)), 4)))
out = pd.DataFrame(res)
save(out, '08_pipeline_audit_model1.csv')
print('\n', out.to_string(index=False))

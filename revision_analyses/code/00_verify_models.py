# -*- coding: utf-8 -*-
"""Identify and verify Model 1 and Model 2 against the performance reported in
the manuscript, and write out their exact test-set confusion matrices.

Model 1  Data_N_PsuedoData_0.65 / PubChem   -> tested on the 78 held-out N-nitroso compounds
Model 2  Data_N_PsuedoData_Tc0.7 / PubChem  -> tested on all 239 Ames-tested N-nitroso compounds
"""
import warnings; warnings.filterwarnings('ignore')
import joblib, numpy as np, pandas as pd
from common import (M1_DATA, M1_PKL, M2_DATA, M2_PKL, AMES, PUBCHEM, TEST,
                    metrics_block, save)

rows = []

# ---- Model 1 --------------------------------------------------------------
d1 = pd.read_csv(M1_DATA, low_memory=False)
d1 = d1[d1['Nitro'] == 1].reset_index(drop=True)
te1 = d1[d1['Fold'] == TEST]
m1 = joblib.load(M1_PKL)
p1 = m1.predict(te1[PUBCHEM])
r = metrics_block(te1['Ames result'], p1, 'Model 1 (test set, n=78)')
r['reported'] = 'acc 0.756 / spe 0.875 / sen 0.726'
r['max_depth'] = m1.max_depth
r['n_estimators'] = m1.n_estimators
rows.append(r)
print('Model 1:', {k: r[k] for k in ('TP', 'FN', 'TN', 'FP', 'accuracy', 'sensitivity', 'specificity')})

# ---- Model 2 --------------------------------------------------------------
# evaluated on the real Ames-tested N-nitroso compounds (none used in its training)
ames = pd.read_csv(AMES, low_memory=False)
te2 = ames[ames['Nitro'] == 1].reset_index(drop=True)
m2 = joblib.load(M2_PKL)
p2 = m2.predict(te2[PUBCHEM])
r = metrics_block(te2['Ames result'], p2, 'Model 2 (all 239 N-nitroso, n=239)')
r['reported'] = 'acc 0.858 / spe 0.677 / sen 0.885'
r['max_depth'] = m2.max_depth
r['n_estimators'] = m2.n_estimators
rows.append(r)
print('Model 2:', {k: r[k] for k in ('TP', 'FN', 'TN', 'FP', 'accuracy', 'sensitivity', 'specificity')})

# Model 2 restricted to the same 78-compound held-out set, for a like-for-like comparison
te2b = te2[te2['Fold'] == TEST]
p2b = m2.predict(te2b[PUBCHEM])
r = metrics_block(te2b['Ames result'], p2b, 'Model 2 (Model 1 test set, n=78)')
r['reported'] = 'not reported in the manuscript'
r['max_depth'] = m2.max_depth
r['n_estimators'] = m2.n_estimators
rows.append(r)

out = pd.DataFrame(rows)
save(out, '00_model_verification.csv')
print(out[['label', 'n', 'TP', 'FN', 'TN', 'FP', 'accuracy', 'sensitivity',
           'specificity', 'distance', 'reported']].to_string(index=False))

# -*- coding: utf-8 -*-
"""Shared paths and helpers for the revision analyses.

Everything here reads from the original study folders; nothing is written back
into them.  All new outputs go to 7.Revision_analyses/results/.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # revision_analyses/
ROOT = os.path.dirname(HERE)                                         # repository root
RESULTS = os.path.join(HERE, 'results')
os.makedirs(RESULTS, exist_ok=True)

# ---------------------------------------------------------------- source files
# Paths resolve against the repository layout (data/, models/).  If this code is
# run inside the original study folder tree instead, the second candidate is used.
def _pick(*candidates):
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]

_STUDY = os.path.dirname(HERE)          # original layout: 'Nitrosamine study'
STUDY = _STUDY   # kept for the scripts that still read from the full study tree

AMES = _pick(
    os.path.join(ROOT, 'data', 'Data_N.csv'),
    os.path.join(_STUDY, '1.pre-process', 'AmesData', 'Data_N.csv'))

# Model 1: nitrosamine subset + analog augmentation (TC 0.65), PubChem fingerprints
M1_DATA = _pick(
    os.path.join(ROOT, 'data', 'Data_N_PsuedoData_0.65.csv'),
    os.path.join(_STUDY, '3.Randomforest', 'Proj-1', 'Nitrosamine', 'TC',
                 'Data_N_PsuedoData_0.65.csv'))
M1_PKL = _pick(
    os.path.join(ROOT, 'models', 'Data_N_PsuedoData_0.65_Pubchem_model.pkl'),
    os.path.join(_STUDY, '3.Randomforest', 'Proj-1', 'Nitrosamine', 'TC',
                 'Data_N_PsuedoData_0.65_Pubchem_model.pkl'))

# Model 2: analog-only dataset (TC 0.7) balanced by oversampling, PubChem fingerprints
M2_DATA = _pick(
    os.path.join(ROOT, 'data', 'Data_N_PsuedoData_Tc0.7.csv'),
    os.path.join(_STUDY, '2.process', 'Training QSAR model with only analogs',
                 'Data_N_PsuedoData_Tc0.7.csv'))
M2_PKL = _pick(
    os.path.join(ROOT, 'models', 'Data_N_PsuedoData_Tc0.7_Pubchem_model.pkl'),
    os.path.join(_STUDY, '4.Analyze', 'Data_N_PsuedoData_Tc0.7_Pubchem_model.pkl'))

# External Enhanced Ames Test set
EAT = _pick(
    os.path.join(ROOT, 'data', 'EAT_nitrosamine_results.csv'),
    os.path.join(_STUDY, 'EAT', 'EAT_nitrosamine_results.csv'))

PUBCHEM = ['PubchemFP%d' % i for i in range(881)]
CPCA = ['FDA%d' % i for i in range(22)]
ALLFP = CPCA + PUBCHEM          # the 903-bit space used for analog similarity search

# Fold coding in Data_N.csv:  1 = held-out test, 2 = CV fold 1, 3 = CV fold 2
TEST, F1, F2 = 1, 2, 3


def load_ames():
    return pd.read_csv(AMES, low_memory=False)


def tanimoto_matrix(A, B):
    """Rows of A vs rows of B, binary Tanimoto.  Returns |A| x |B|."""
    A = np.asarray(A, dtype=np.float32)
    B = np.asarray(B, dtype=np.float32)
    inter = A @ B.T
    a = A.sum(1)[:, None]
    b = B.sum(1)[None, :]
    union = a + b - inter
    with np.errstate(divide='ignore', invalid='ignore'):
        tc = np.where(union > 0, inter / union, 0.0)
    return tc


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def confusion(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return tp, fn, tn, fp


def metrics_block(y_true, y_pred, label=''):
    tp, fn, tn, fp = confusion(y_true, y_pred)
    sen, sen_lo, sen_hi = wilson(tp, tp + fn)
    spe, spe_lo, spe_hi = wilson(tn, tn + fp)
    acc, acc_lo, acc_hi = wilson(tp + tn, tp + fn + tn + fp)
    dist = float(np.sqrt((1 - sen) ** 2 + (1 - spe) ** 2))
    return dict(label=label, n=tp + fn + tn + fp, n_pos=tp + fn, n_neg=tn + fp,
                TP=tp, FN=fn, TN=tn, FP=fp,
                accuracy=round(acc, 4), acc_lo=round(acc_lo, 4), acc_hi=round(acc_hi, 4),
                sensitivity=round(sen, 4), sen_lo=round(sen_lo, 4), sen_hi=round(sen_hi, 4),
                specificity=round(spe, 4), spe_lo=round(spe_lo, 4), spe_hi=round(spe_hi, 4),
                distance=round(dist, 4))


def save(df, name):
    p = os.path.join(RESULTS, name)
    df.to_csv(p, index=False)
    print('  -> %s  (%d rows)' % (name, len(df)))
    return p

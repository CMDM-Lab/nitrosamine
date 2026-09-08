# -*- coding: utf-8 -*-
"""Confidence intervals, confusion matrices and probability-based metrics.

Part 1  Every random-forest run in the study (the 36 models of Table 2, the 24
        analog-only models of Table 3 and the supplementary variants) is parsed
        out of its RF-Log.txt, converted back to an exact confusion matrix and
        given 95% Wilson intervals.  ->  02_all_models_with_CI.csv
Part 2  Model 1 and Model 2 are re-run to obtain predicted probabilities, from
        which AUROC (with 2000-fold bootstrap CI), average precision, Brier
        score and a 5-bin calibration table are computed.
        ->  02_probability_metrics.csv, 02_calibration.csv, 02_calibration.png
"""
import warnings; warnings.filterwarnings('ignore')
import os, re, glob, joblib, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from common import (STUDY, RESULTS, M1_DATA, M1_PKL, M2_DATA, M2_PKL, AMES,
                    PUBCHEM, TEST, wilson, save)

# ------------------------------------------------------------------ Part 1
BLOCK = re.compile(
    r'#Test\s*\n\s*precision\s+recall\s+f1-score\s+support\s*\n\s*\n'
    r'\s*Neg\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*\n'
    r'\s*Pos\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)')

rows = []
for path in sorted(glob.glob(os.path.join(STUDY, '**', '*RF-Log.txt'), recursive=True)):
    txt = open(path, encoding='utf-8', errors='replace').read()
    m = BLOCK.search(txt)
    if not m:
        continue
    spe, n_neg = float(m.group(2)), int(m.group(4))
    sen, n_pos = float(m.group(6)), int(m.group(8))
    tn = int(round(spe * n_neg)); fp = n_neg - tn
    tp = int(round(sen * n_pos)); fn = n_pos - tp
    md = re.search(r'Best parameter:\s*(\d+)', txt)
    acc_p, acc_lo, acc_hi = wilson(tp + tn, n_pos + n_neg)
    sen_p, sen_lo, sen_hi = wilson(tp, n_pos)
    spe_p, spe_lo, spe_hi = wilson(tn, n_neg)
    rows.append(dict(
        run=os.path.basename(path).replace('_RF-Log.txt', ''),
        folder=os.path.relpath(os.path.dirname(path), STUDY),
        max_depth=int(md.group(1)) if md else None,
        n=n_pos + n_neg, n_pos=n_pos, n_neg=n_neg, TP=tp, FN=fn, TN=tn, FP=fp,
        accuracy=round(acc_p, 4), acc_lo=round(acc_lo, 3), acc_hi=round(acc_hi, 3),
        sensitivity=round(sen_p, 4), sen_lo=round(sen_lo, 3), sen_hi=round(sen_hi, 3),
        specificity=round(spe_p, 4), spe_lo=round(spe_lo, 3), spe_hi=round(spe_hi, 3),
        distance=round(float(np.sqrt((1 - sen_p) ** 2 + (1 - spe_p) ** 2)), 4)))

allm = pd.DataFrame(rows).sort_values(['folder', 'run'])
save(allm, '02_all_models_with_CI.csv')
print('parsed %d random-forest runs' % len(allm))

# ------------------------------------------------------------------ Part 2
def boot_auc(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); p = np.asarray(p)
    out = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        out.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


prob_rows, calib_rows, curves = [], [], {}

d1 = pd.read_csv(M1_DATA, low_memory=False)
d1 = d1[d1['Nitro'] == 1].reset_index(drop=True)
te1 = d1[d1['Fold'] == TEST]
ames = pd.read_csv(AMES, low_memory=False)
te2 = ames[ames['Nitro'] == 1].reset_index(drop=True)

for tag, te, pkl in (('Model 1 (78 held-out)', te1, M1_PKL),
                     ('Model 2 (239 Ames-tested)', te2, M2_PKL)):
    mdl = joblib.load(pkl)
    y = te['Ames result'].to_numpy().astype(int)
    p = mdl.predict_proba(te[PUBCHEM])[:, 1]
    lo, hi = boot_auc(y, p)
    prob_rows.append(dict(model=tag, n=len(y), n_pos=int(y.sum()), n_neg=int((1 - y).sum()),
                          AUROC=round(roc_auc_score(y, p), 4),
                          AUROC_lo=round(lo, 3), AUROC_hi=round(hi, 3),
                          average_precision=round(average_precision_score(y, p), 4),
                          Brier=round(brier_score_loss(y, p), 4),
                          prevalence=round(float(y.mean()), 4),
                          Brier_baseline=round(brier_score_loss(y, np.full_like(p, y.mean())), 4)))
    edges = np.linspace(0, 1, 6)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b if b < 1 else p <= 1)
        if m.sum():
            calib_rows.append(dict(model=tag, bin='%.1f-%.1f' % (a, b), n=int(m.sum()),
                                   mean_predicted=round(float(p[m].mean()), 4),
                                   observed_positive=round(float(y[m].mean()), 4)))
    curves[tag] = (p, y)

save(pd.DataFrame(prob_rows), '02_probability_metrics.csv')
save(pd.DataFrame(calib_rows), '02_calibration.csv')

fig, ax = plt.subplots(figsize=(4.6, 4.4))
ax.plot([0, 1], [0, 1], 'k--', lw=1, label='perfect calibration')
for tag, (p, y) in curves.items():
    sub = pd.DataFrame(calib_rows)
    sub = sub[sub['model'] == tag]
    ax.plot(sub['mean_predicted'], sub['observed_positive'], 'o-', label=tag, ms=5)
ax.set_xlabel('mean predicted probability'); ax.set_ylabel('observed positive fraction')
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=7); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(RESULTS, '02_calibration.png'), dpi=300)
print('  -> 02_calibration.png')

pd.set_option('display.width', 200)
print('\n', pd.DataFrame(prob_rows).to_string(index=False))
print('\n', pd.DataFrame(calib_rows).to_string(index=False))

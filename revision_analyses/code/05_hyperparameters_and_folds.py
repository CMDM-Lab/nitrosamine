# -*- coding: utf-8 -*-
"""Full hyperparameter report and two-fold cross-validation variability.

The training script tunes exactly one hyperparameter, max_depth, over the grid
1, 3, 5, ..., 99 (50 values); everything else is fixed at n_estimators = 100,
criterion = 'gini', bootstrap = True and the scikit-learn defaults.  The saved
*_Fold_1_test.txt / *_Fold_2_test.txt matrices hold the whole search:
  row 0 max_depth, row 1 train specificity, row 2 train sensitivity,
  row 3 validation specificity, row 4 validation sensitivity,
  row 5 score = (validation specificity + validation sensitivity) / 2

Outputs
  05_hyperparameter_search.csv   grid, per-fold optimum, selected value,
                                 fold-to-fold spread and the train/validation
                                 gap at the selected depth
"""
import warnings; warnings.filterwarnings('ignore')
import os, re, glob, numpy as np, pandas as pd
from common import STUDY, save

rows = []
for f1 in sorted(glob.glob(os.path.join(STUDY, '**', '*_Fold_1_test.txt'), recursive=True)):
    f2 = f1.replace('_Fold_1_test.txt', '_Fold_2_test.txt')
    log = f1.replace('_Fold_1_test.txt', '_RF-Log.txt')
    if not (os.path.exists(f2) and os.path.exists(log)):
        continue
    A, B = np.loadtxt(f1), np.loadtxt(f2)
    txt = open(log, encoding='utf-8', errors='replace').read()
    m = re.search(r'Best parameter:\s*(\d+)', txt)
    if m is None:
        continue
    sel = int(m.group(1))
    grid = A[0].astype(int)
    j = int(np.argmin(np.abs(grid - sel)))          # nearest grid point to the selection
    rows.append(dict(
        run=os.path.basename(f1).replace('_Fold_1_test.txt', ''),
        folder=os.path.relpath(os.path.dirname(f1), STUDY),
        tuned_parameter='max_depth',
        grid='%d to %d step %d (%d values)' % (grid.min(), grid.max(),
                                               grid[1] - grid[0], len(grid)),
        fixed='n_estimators=100, criterion=gini, bootstrap=True, others scikit-learn defaults',
        fold1_best_depth=int(A[0][int(np.argmax(A[5]))]),
        fold2_best_depth=int(B[0][int(np.argmax(B[5]))]),
        selected_depth=sel,
        fold1_best_score=round(float(A[5].max()), 4),
        fold2_best_score=round(float(B[5].max()), 4),
        score_gap_between_folds=round(abs(float(A[5].max() - B[5].max())), 4),
        fold1_score_at_selected=round(float(A[5][j]), 4),
        fold2_score_at_selected=round(float(B[5][j]), 4),
        cv_score_mean=round(float((A[5][j] + B[5][j]) / 2), 4),
        cv_score_sd=round(float(np.std([A[5][j], B[5][j]], ddof=1)), 4),
        fold1_train_spec_at_selected=round(float(A[1][j]), 4),
        fold1_train_sens_at_selected=round(float(A[2][j]), 4),
        fold1_val_spec_at_selected=round(float(A[3][j]), 4),
        fold1_val_sens_at_selected=round(float(A[4][j]), 4),
        train_minus_val_score_fold1=round(float((A[1][j] + A[2][j]) / 2 - A[5][j]), 4),
        train_minus_val_score_fold2=round(float((B[1][j] + B[2][j]) / 2 - B[5][j]), 4)))

out = pd.DataFrame(rows).sort_values(['folder', 'run'])
save(out, '05_hyperparameter_search.csv')
pd.set_option('display.width', 230)
key = out[out['run'].str.contains('PsuedoData_0.65|PsuedoData_Tc0.7')]
print(key[['run', 'selected_depth', 'fold1_best_depth', 'fold2_best_depth',
           'cv_score_mean', 'cv_score_sd', 'score_gap_between_folds',
           'train_minus_val_score_fold1', 'train_minus_val_score_fold2']].to_string(index=False))
print('\nfold-to-fold best-score gap over all %d runs: median %.3f, max %.3f'
      % (len(out), out['score_gap_between_folds'].median(), out['score_gap_between_folds'].max()))
print('fold-to-fold best-depth disagreement: median %d grid steps, max %d'
      % (int(((out['fold1_best_depth'] - out['fold2_best_depth']).abs() / 2).median()),
         int(((out['fold1_best_depth'] - out['fold2_best_depth']).abs() / 2).max())))

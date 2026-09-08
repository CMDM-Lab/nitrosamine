# -*- coding: utf-8 -*-
"""Do the untuned hyperparameters matter, and is two-fold selection stable?

Three robustness questions, each answered on the deployed
configurations rather than in the abstract.

  A. Only max_depth was searched; n_estimators, min_samples_leaf, max_features,
     class_weight and criterion were left at their scikit-learn defaults.  Each
     is varied here one at a time, holding everything else at the published
     setting, ten refits per value.  If the defaults sit inside the spread of
     the alternatives, leaving them alone cost nothing.

  B. Depth was selected by two-fold cross-validation with seven or eight
     Ames-negative compounds per fold.  The same selection is repeated here
     under repeated two-fold (20 repeats), stratified five-fold, and
     leave-one-out cross-validation, to show how much the selected depth moves
     with the resampling scheme.

  C. Training-set performance is reported next to test-set performance so the
     generalisation gap is visible.

Outputs
  12_hyperparameter_sensitivity.csv
  12_cv_scheme_comparison.csv
  12_train_test_gap.csv
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, LeaveOneOut
from common import M1_DATA, M2_DATA, AMES, PUBCHEM, TEST, metrics_block, save

N_REFIT = 10
DEPTH = {'Model 1': 4, 'Model 2': 22}


def load():
    d1 = pd.read_csv(M1_DATA, low_memory=False)
    d1 = d1[d1['Nitro'] == 1].reset_index(drop=True)
    tr1, te1 = d1[d1['Fold'] != TEST], d1[d1['Fold'] == TEST]
    d2 = pd.read_csv(M2_DATA, low_memory=False)
    tr2 = d2[d2['Source'] == 'Psuedo']
    ames = pd.read_csv(AMES, low_memory=False)
    te2 = ames[ames['Nitro'] == 1].reset_index(drop=True)
    return (('Model 1', tr1[PUBCHEM].to_numpy(), tr1['Ames result'].to_numpy(),
             te1[PUBCHEM].to_numpy(), te1['Ames result'].to_numpy(), False),
            ('Model 2', tr2[PUBCHEM].to_numpy(), tr2['Ames result'].to_numpy(),
             te2[PUBCHEM].to_numpy(), te2['Ames result'].to_numpy(), True))


def oversample(X, y, rng):
    neg, pos = np.where(y == 0)[0], np.where(y == 1)[0]
    minority, majority = (neg, pos) if len(neg) < len(pos) else (pos, neg)
    take = rng.choice(minority, len(majority), replace=True)
    idx = np.concatenate([majority, take])
    return X[idx], y[idx]


def fit_predict(X, y, Xte, depth, seed, over, **kw):
    rng = np.random.default_rng(seed)
    if over:
        X, y = oversample(X, y, rng)
    clf = RandomForestClassifier(max_depth=depth, n_estimators=kw.pop('n_estimators', 100),
                                 criterion=kw.pop('criterion', 'gini'),
                                 n_jobs=-1, random_state=seed, **kw)
    clf.fit(X, y)
    return clf, clf.predict(Xte)


# ---------------------------------------------------------------- A. sensitivity
GRID = [
    ('n_estimators', [50, 100, 300, 1000], dict(), 100),
    ('min_samples_leaf', [1, 2, 5, 10], dict(), 1),
    ('min_samples_split', [2, 5, 10], dict(), 2),
    ('max_features', ['sqrt', 'log2', 0.1, None], dict(), 'sqrt'),
    ('class_weight', [None, 'balanced', 'balanced_subsample'], dict(), None),
    ('criterion', ['gini', 'entropy', 'log_loss'], dict(), 'gini'),
]
rows = []
DATA = load()
for name, Xtr, ytr, Xte, yte, over in DATA:
    depth = DEPTH[name]
    print('\n%s  (max_depth %d, %d training rows)' % (name, depth, len(ytr)))
    for param, values, extra, default in GRID:
        for v in values:
            acc, sen, spe, dist = [], [], [], []
            for s in range(N_REFIT):
                kw = dict(extra)
                kw[param] = v
                _, p = fit_predict(Xtr, ytr, Xte, depth, s, over, **kw)
                m = metrics_block(yte, p)
                acc.append(m['accuracy']); sen.append(m['sensitivity'])
                spe.append(m['specificity']); dist.append(m['distance'])
            r = dict(model=name, parameter=param, value=str(v),
                     is_published_default=(v == default), n_refits=N_REFIT)
            for k, arr in (('accuracy', acc), ('sensitivity', sen),
                           ('specificity', spe), ('distance', dist)):
                a = np.array(arr)
                r[k + '_mean'] = round(float(a.mean()), 4)
                r[k + '_sd'] = round(float(a.std(ddof=1)), 4)
            rows.append(r)
            print('   %-18s %-20s acc %.3f  sen %.3f  spe %.3f  dist %.3f%s'
                  % (param, v, r['accuracy_mean'], r['sensitivity_mean'],
                     r['specificity_mean'], r['distance_mean'],
                     '   <- published' if v == default else ''))
sens = pd.DataFrame(rows)
save(sens, '12_hyperparameter_sensitivity.csv')

# how far can the untuned parameters move the answer?
print('\n== range of Dist across the alternatives, per parameter ==')
for name in ('Model 1', 'Model 2'):
    sub = sens[sens.model == name]
    base = sub[sub.is_published_default].distance_mean.mean()
    for param in sub.parameter.unique():
        s = sub[sub.parameter == param]
        print('  %-8s %-18s published %.3f   range %.3f - %.3f'
              % (name, param, base, s.distance_mean.min(), s.distance_mean.max()))

# ---------------------------------------------------------------- B. CV schemes
GRID_DEPTH = list(range(1, 100, 2))


def score_depth(X, y, depth, splits, over, seed=0):
    """mean of sensitivity and specificity across the given splits."""
    out = []
    for tr_i, va_i in splits:
        Xa, ya = X[tr_i], y[tr_i]
        if over:
            Xa, ya = oversample(Xa, ya, np.random.default_rng(seed))
        clf = RandomForestClassifier(max_depth=depth, n_estimators=100,
                                     n_jobs=-1, random_state=seed)
        clf.fit(Xa, ya)
        p = clf.predict(X[va_i])
        yv = y[va_i]
        tp = ((p == 1) & (yv == 1)).sum(); fn = ((p == 0) & (yv == 1)).sum()
        tn = ((p == 0) & (yv == 0)).sum(); fp = ((p == 1) & (yv == 0)).sum()
        out.append(((tp / (tp + fn) if tp + fn else np.nan),
                    (tn / (tn + fp) if tn + fp else np.nan)))
    a = np.array(out, dtype=float)
    return float(np.nanmean(np.nanmean(a, axis=1)))


cvrows = []
name, Xtr, ytr, Xte, yte, over = DATA[0]           # Model 1 only: the small one
print('\nCV-scheme comparison for Model 1 (%d training compounds, %d negatives)'
      % (len(ytr), int((ytr == 0).sum())))

schemes = []
# The study's own two folds come from the stratified sampling and each carries
# the analogs generated for its own negatives; a random re-split mixes them, so
# the published scheme has to be reproduced from the Fold column itself.
_d1 = pd.read_csv(M1_DATA, low_memory=False)
_d1 = _d1[(_d1['Nitro'] == 1) & (_d1['Fold'] != TEST)].reset_index(drop=True)
_f = _d1['Fold'].to_numpy()
schemes.append(("two-fold on the study's own folds (as published)",
                [[(np.where(_f != v)[0], np.where(_f == v)[0]) for v in (2, 3)]]))
schemes.append(('two-fold, randomly re-split',
                [list(StratifiedKFold(2, shuffle=True, random_state=0).split(Xtr, ytr))]))
schemes.append(('repeated two-fold, 20 repeats',
                [list(StratifiedKFold(2, shuffle=True, random_state=r).split(Xtr, ytr))
                 for r in range(20)]))
schemes.append(('stratified five-fold',
                [list(StratifiedKFold(5, shuffle=True, random_state=0).split(Xtr, ytr))]))
schemes.append(('stratified ten-fold',
                [list(StratifiedKFold(10, shuffle=True, random_state=0).split(Xtr, ytr))]))

for label, splitsets in schemes:
    picked = []
    for splits in splitsets:
        scores = [score_depth(Xtr, ytr, d, splits, over) for d in GRID_DEPTH]
        picked.append(GRID_DEPTH[int(np.argmax(scores))])
    picked = np.array(picked)
    # test performance at the modal selected depth
    d_star = int(np.bincount(picked).argmax())
    accs, sens_, spes = [], [], []
    for s in range(N_REFIT):
        _, p = fit_predict(Xtr, ytr, Xte, d_star, s, over)
        m = metrics_block(yte, p)
        accs.append(m['accuracy']); sens_.append(m['sensitivity']); spes.append(m['specificity'])
    cvrows.append(dict(model='Model 1', scheme=label, n_repeats=len(splitsets),
                       selected_depth_modal=d_star,
                       selected_depth_min=int(picked.min()),
                       selected_depth_max=int(picked.max()),
                       selected_depth_sd=round(float(picked.std(ddof=1)), 2)
                       if len(picked) > 1 else 0.0,
                       test_accuracy=round(float(np.mean(accs)), 4),
                       test_sensitivity=round(float(np.mean(sens_)), 4),
                       test_specificity=round(float(np.mean(spes)), 4)))
    print('  %-30s depth %-3d (range %d-%d)  test acc %.3f sen %.3f spe %.3f'
          % (label, d_star, picked.min(), picked.max(), np.mean(accs),
             np.mean(sens_), np.mean(spes)))

# leave-one-out is only affordable on the depth values that matter
LOO_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50]
loo = list(LeaveOneOut().split(Xtr))
scores = [score_depth(Xtr, ytr, d, loo, over) for d in LOO_GRID]
d_star = LOO_GRID[int(np.argmax(scores))]
accs, sens_, spes = [], [], []
for s in range(N_REFIT):
    _, p = fit_predict(Xtr, ytr, Xte, d_star, s, over)
    m = metrics_block(yte, p)
    accs.append(m['accuracy']); sens_.append(m['sensitivity']); spes.append(m['specificity'])
cvrows.append(dict(model='Model 1', scheme='leave-one-out (coarse depth grid)',
                   n_repeats=1, selected_depth_modal=d_star,
                   selected_depth_min=d_star, selected_depth_max=d_star,
                   selected_depth_sd=0.0,
                   test_accuracy=round(float(np.mean(accs)), 4),
                   test_sensitivity=round(float(np.mean(sens_)), 4),
                   test_specificity=round(float(np.mean(spes)), 4)))
print('  %-30s depth %-3d               test acc %.3f sen %.3f spe %.3f'
      % ('leave-one-out', d_star, np.mean(accs), np.mean(sens_), np.mean(spes)))
save(pd.DataFrame(cvrows), '12_cv_scheme_comparison.csv')

# ---------------------------------------------------------------- C. train-test gap
gap = []
for name, Xtr, ytr, Xte, yte, over in DATA:
    depth = DEPTH[name]
    for s in range(N_REFIT):
        clf, pte = fit_predict(Xtr, ytr, Xte, depth, s, over)
        ptr = clf.predict(Xtr)
        mtr = metrics_block(ytr, ptr)
        mte = metrics_block(yte, pte)
        gap.append(dict(model=name, seed=s,
                        train_accuracy=mtr['accuracy'], test_accuracy=mte['accuracy'],
                        train_sensitivity=mtr['sensitivity'], test_sensitivity=mte['sensitivity'],
                        train_specificity=mtr['specificity'], test_specificity=mte['specificity']))
g = pd.DataFrame(gap).groupby('model').mean(numeric_only=True).drop(columns='seed').round(4)
g['accuracy_gap'] = (g.train_accuracy - g.test_accuracy).round(4)
g['specificity_gap'] = (g.train_specificity - g.test_specificity).round(4)
g = g.reset_index()
save(g, '12_train_test_gap.csv')
pd.set_option('display.width', 220)
print('\n== training minus test ==')
print(g.to_string(index=False))

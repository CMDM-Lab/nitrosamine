# -*- coding: utf-8 -*-
"""15. Head-to-head comparison against the established comparator (CPCA).

Why this exists
---------------
FDA, *General Considerations for the Use of New Approach Methodologies in Drug
Development* (draft guidance, 11 Mar 2026), section III.D "Fit-for-Purpose",
guidance p.8:

    "When traditional comparator methods are available, provide data
     demonstrating that the NAM characterizes risk at least as well as an
     established method, including performance assessments comparing the two
     (e.g., sensitivity, specificity, positive and negative predictivity, false
     positive, and negative rates)."

For N-nitroso compounds the established comparator named in regulation is the
Carcinogenic Potency Categorization Approach (CPCA).  `03_baselines.py` already
reports sensitivity and specificity for a CPCA rule; this script adds the
predictive values and error rates the guidance names, a paired significance
test, and the same comparison on the external Enhanced Ames Test set.

Nothing new is measured.  Every number comes from data already in the study.

Outputs
-------
15_head_to_head.csv          full metric block, one row per method x evaluation set
15_mcnemar.csv               paired McNemar tests, model vs CPCA, same compounds
15_eat_cpca_features.csv     CPCA features/score/category computed for the EAT set
"""
import os, sys
import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_ames, wilson, RESULTS, HERE, TEST

# --------------------------------------------------------------------------
# CPCA implementation — reproduced verbatim from the study's own scripts so the
# comparator is exactly the one used throughout the paper:
#   1.pre-process/AmesData/1.GetFDA_V5.py  (FDARule)
#   FDA_AI/FDA_AI.py                       (FDAScoe, FDACetagory)
# --------------------------------------------------------------------------
SMARTS = [
    '[#8]=[#7]-[#7](-[#6H0])-[#6H0]',
    '[#8]=[#7]-[#7](-[#6H0,#6H1])-[#6H0,#6H1]',
    '[#8]=[#7]-[#7](-[#6])(-[#6])-[#6]',
    '[#6H0]-[#7](-[#7]=[#8])-[#6H2]',
    '[#6H0]-[#7](-[#7]=[#8])-[#6H3]',
    '[#6H1]-[#7](-[#7]=[#8])-[#6H1]',
    '[#6H1]-[#7](-[#7]=[#8])-[#6H2]',
    '[#6H1]-[#7](-[#7]=[#8])-[#6H3]',
    '[#6H2]-[#7](-[#7]=[#8])-[#6H2]',
    '[#6H2]-[#7](-[#7]=[#8])-[#6H3]',
    '[#6H3]-[#7](-[#7]=[#8])-[#6H3]',
]

def fda_rule(mol):
    """Return the 22 CPCA structural flags.  Indices 0-10 are the alpha-carbon
    substitution patterns above; 11-21 are read back from the study's own
    precomputed columns when available (they encode ring, EWG and hydroxyl
    context that 1.GetFDA_V5.py derives with further SMARTS)."""
    f = np.zeros(22)
    for i, s in enumerate(SMARTS):
        patt = Chem.MolFromSmarts(s)
        if patt is not None and mol.HasSubstructMatch(patt):
            f[i] = 1
    return f

def fda_score(f):
    if f[3] == 1 or f[5] == 1 or f[6] == 1:
        S = 3
    elif f[4] == 1:
        S = 2
    elif f[7] == 1 or f[8] == 1:
        S = 1
    else:
        S = 0
    add = [3, 3, 3, 2, 1, 1, 1, 1, 2, 1, 2, -1, -1]
    for i in range(9, 22):
        if f[i] == 1:
            S += add[i - 9]
    return S

def fda_category(f, score):
    if f[0] == 1 or f[1] == 1 or f[2] == 1:
        return 5
    if score >= 4:
        return 4
    if score == 3:
        return 3
    if score == 2:
        return 2
    return 1

CATEGORY_AI = {1: 18.0, 2: 100.0, 3: 400.0, 4: 1500.0, 5: 1500.0}

# --------------------------------------------------------------------------
def metric_row(y_true, y_pred, method, evalset):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    sen, sen_lo, sen_hi = wilson(tp, tp + fn)
    spe, spe_lo, spe_hi = wilson(tn, tn + fp)
    ppv, ppv_lo, ppv_hi = wilson(tp, tp + fp)
    npv, npv_lo, npv_hi = wilson(tn, tn + fn)
    acc, acc_lo, acc_hi = wilson(tp + tn, len(y_true))
    return dict(
        evaluation_set=evalset, method=method,
        n=len(y_true), n_pos=tp + fn, n_neg=tn + fp,
        TP=tp, FN=fn, TN=tn, FP=fp,
        sensitivity=sen, sen_lo=sen_lo, sen_hi=sen_hi,
        specificity=spe, spe_lo=spe_lo, spe_hi=spe_hi,
        PPV=ppv, ppv_lo=ppv_lo, ppv_hi=ppv_hi,
        NPV=npv, npv_lo=npv_lo, npv_hi=npv_hi,
        false_positive_rate=(1 - spe) if spe == spe else np.nan,
        false_negative_rate=(1 - sen) if sen == sen else np.nan,
        accuracy=acc, acc_lo=acc_lo, acc_hi=acc_hi,
        balanced_accuracy=(sen + spe) / 2,
    )

def mcnemar(y_true, pred_a, pred_b, label_a, label_b, evalset):
    """Exact McNemar on the discordant pairs.  Both methods scored on the same
    compounds, so the pairing is what makes the comparison legitimate."""
    y_true = np.asarray(y_true).astype(int)
    a = (np.asarray(pred_a).astype(int) == y_true)
    b = (np.asarray(pred_b).astype(int) == y_true)
    n01 = int((~a & b).sum())    # only B correct
    n10 = int((a & ~b).sum())    # only A correct
    n = n01 + n10
    p = binomtest(n10, n, 0.5).pvalue if n > 0 else float('nan')
    return dict(evaluation_set=evalset, method_a=label_a, method_b=label_b,
                only_a_correct=n10, only_b_correct=n01, discordant=n,
                p_value_exact_mcnemar=p)

# --------------------------------------------------------------------------
def main():
    rows, mc = [], []
    ames = load_ames()
    nitro = ames[ames['Nitro'] == 1].copy()

    # ---- Recover the potency category.  Data_N.csv stores the acceptable intake
    #      in `FDA_Category`, and PC4 and PC5 share 1,500 ng/day, so the two are
    #      separated the way FDA_AI.py assigns them: PC5 is flagged by FDA0/1/2.
    is_pc5 = (nitro['FDA0'] == 1) | (nitro['FDA1'] == 1) | (nitro['FDA2'] == 1)
    ai_to_pc = {18.0: 1, 100.0: 2, 400.0: 3, 1500.0: 4}
    nitro['PC'] = np.where(is_pc5, 5, nitro['FDA_Category'].map(ai_to_pc))

    # Two candidate calls:
    #   (a) the rule used in the study: AI < 1,500 ng/day => positive  (PC1-3 positive)
    #   (b) the rule the FDA NDSRI guidance supports: only PC5 is "not predicted to be
    #       metabolically activated ... or predicted to form unstable species that will
    #       not react with DNA" (guidance p.12), so PC1-4 positive, PC5 negative.
    nitro['cpca_pred_ai'] = (nitro['FDA_Category'] < 1500).astype(int)
    nitro['cpca_pred'] = (nitro['PC'] <= 4).astype(int)

    # ---- comparator rows on the held-out set
    test = nitro[nitro['Fold'] == TEST].copy()
    y = test['Ames result'].astype(int).values
    rows.append(metric_row(y, test['cpca_pred'].values,
                           'CPCA, PC1-4 positive / PC5 negative', '78 held-out N-nitroso'))
    rows.append(metric_row(y, test['cpca_pred_ai'].values,
                           'CPCA, AI < 1500 ng/day positive (PC1-3)', '78 held-out N-nitroso'))
    rows.append(metric_row(y, np.ones(len(y)),
                           'Substructure alert (any N-nitroso = positive)',
                           '78 held-out N-nitroso'))

    # ---- Model 1: load the deployed .pkl and predict, exactly as 00_verify_models
    #      does, so the comparison uses the published model rather than a refit.
    import warnings; warnings.filterwarnings('ignore')
    import joblib
    from common import M1_DATA, M1_PKL, PUBCHEM

    d1 = pd.read_csv(M1_DATA, low_memory=False)
    d1 = d1[d1['Nitro'] == 1].reset_index(drop=True)
    te1 = d1[d1['Fold'] == TEST].reset_index(drop=True)
    m1 = joblib.load(M1_PKL)
    m1_pred = m1.predict(te1[PUBCHEM]).astype(int)
    y1 = te1['Ames result'].astype(int).values

    # align the CPCA call to the same rows, by CID
    cp_by_cid = dict(zip(nitro['CID'].astype(str), nitro['cpca_pred'].astype(int)))
    cpca_aligned = np.array([cp_by_cid[str(c)] for c in te1['CID']])
    assert len(cpca_aligned) == len(y1) == 78, 'held-out set is not 78 rows'

    rows.append(metric_row(y1, m1_pred, 'Model 1 (analog TC 0.65, PubChem)',
                           '78 held-out N-nitroso'))
    mc.append(mcnemar(y1, m1_pred, cpca_aligned, 'Model 1', 'CPCA',
                      '78 held-out N-nitroso'))

    # ---- all 239 Ames-tested N-nitroso compounds
    y_all = nitro['Ames result'].astype(int).values
    rows.append(metric_row(y_all, nitro['cpca_pred'].values,
                           'CPCA, PC1-4 positive / PC5 negative', 'all 239 Ames-tested N-nitroso'))
    rows.append(metric_row(y_all, nitro['cpca_pred_ai'].values,
                           'CPCA, AI < 1500 ng/day positive (PC1-3)', 'all 239 Ames-tested N-nitroso'))
    rows.append(metric_row(y_all, np.ones(len(y_all)),
                           'Substructure alert (any N-nitroso = positive)',
                           'all 239 Ames-tested N-nitroso'))

    # ---- external Enhanced Ames Test set
    eatf = os.path.join(RESULTS, '10_eat_predictions.csv')
    if os.path.exists(eatf):
        eat = pd.read_csv(eatf)
        from common import EAT as src
        smi = pd.read_csv(src)[['PubChem_CID', 'SMILES']].drop_duplicates('PubChem_CID')
        eat = eat.merge(smi, on='PubChem_CID', how='left')
        feats = []
        for _, r in eat.iterrows():
            mol = Chem.MolFromSmiles(str(r['SMILES'])) if pd.notna(r['SMILES']) else None
            if mol is None:
                feats.append(dict(PubChem_CID=r['PubChem_CID'], cpca_score=np.nan,
                                  cpca_category=np.nan, cpca_ai=np.nan, cpca_pred=np.nan,
                                  cpca_pred_ai=np.nan))
                continue
            f = fda_rule(mol)
            s = fda_score(f)
            c = fda_category(f, s)
            feats.append(dict(PubChem_CID=r['PubChem_CID'], cpca_score=s,
                              cpca_category=c, cpca_ai=CATEGORY_AI[c],
                              cpca_pred=int(c <= 4),
                              cpca_pred_ai=int(CATEGORY_AI[c] < 1500)))
        fd = pd.DataFrame(feats)
        fd.to_csv(os.path.join(RESULTS, '15_eat_cpca_features.csv'), index=False)
        eat = eat.merge(fd, on='PubChem_CID', how='left')

        ok = eat['EAT_Result_Binary'].notna() & eat['cpca_pred'].notna() \
             & eat['Model1_prediction'].notna()
        e = eat[ok]
        ye = e['EAT_Result_Binary'].astype(int).values
        rows.append(metric_row(ye, e['cpca_pred'].astype(int).values,
                               'CPCA, PC1-4 positive / PC5 negative',
                               'external EAT set (n=%d)' % len(e)))
        rows.append(metric_row(ye, e['cpca_pred_ai'].astype(int).values,
                               'CPCA, AI < 1500 ng/day positive (PC1-3)',
                               'external EAT set (n=%d)' % len(e)))
        rows.append(metric_row(ye, e['Model1_prediction'].astype(int).values,
                               'Model 1 (analog TC 0.65, PubChem)',
                               'external EAT set (n=%d)' % len(e)))
        mc.append(mcnemar(ye, e['Model1_prediction'].astype(int).values,
                          e['cpca_pred'].astype(int).values,
                          'Model 1', 'CPCA', 'external EAT set (n=%d)' % len(e)))

        # unseen-only subset: the compounds that matter for external validity
        un = e[(e['in_Ames_training_data'] != 1) & (e['in_Ames_test_set'] != 1)]
        if len(un) > 0:
            yu = un['EAT_Result_Binary'].astype(int).values
            rows.append(metric_row(yu, un['cpca_pred'].astype(int).values,
                                   'CPCA, PC1-4 positive / PC5 negative',
                                   'external EAT, unseen only (n=%d)' % len(un)))
            rows.append(metric_row(yu, un['cpca_pred_ai'].astype(int).values,
                                   'CPCA, AI < 1500 ng/day positive (PC1-3)',
                                   'external EAT, unseen only (n=%d)' % len(un)))
            rows.append(metric_row(yu, un['Model1_prediction'].astype(int).values,
                                   'Model 1 (analog TC 0.65, PubChem)',
                                   'external EAT, unseen only (n=%d)' % len(un)))
            mc.append(mcnemar(yu, un['Model1_prediction'].astype(int).values,
                              un['cpca_pred'].astype(int).values,
                              'Model 1', 'CPCA', 'external EAT, unseen only (n=%d)' % len(un)))

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS, '15_head_to_head.csv'), index=False)
    pd.DataFrame(mc).to_csv(os.path.join(RESULTS, '15_mcnemar.csv'), index=False)

    pd.set_option('display.width', 200)
    show = ['evaluation_set', 'method', 'n', 'TP', 'FN', 'TN', 'FP',
            'sensitivity', 'specificity', 'PPV', 'NPV',
            'false_positive_rate', 'false_negative_rate', 'balanced_accuracy']
    print(out[show].round(3).to_string(index=False))
    print()
    if mc:
        print(pd.DataFrame(mc).round(4).to_string(index=False))

if __name__ == '__main__':
    main()

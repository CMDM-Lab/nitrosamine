# -*- coding: utf-8 -*-
"""Formal applicability domain (AD) analysis for Model 1 and Model 2.

Feature space : the 881-bit PubChem fingerprint, i.e. the actual model input.
Similarity    : Tanimoto coefficient (TC); distance d = 1 - TC.

Two AD criteria are fitted on the training set and applied to held-out compounds.

  (A) Nearest-neighbour similarity  [primary, reported in the manuscript]
      in-domain  <=>  TC to the closest training compound >= T
      T is the 5th percentile of the training set's own leave-one-out
      nearest-neighbour similarity, so 95% of the training chemistry is inside
      its own domain by construction.  A grid of fixed thresholds (0.6-0.9,
      matching the analog-selection grid used in the study) is reported too.

  (B) kNN distance density  [secondary, stricter]
      Sahigara et al., J. Cheminform. 2013, 5:27 - the usual operationalisation
      of OECD QSAR validation principle 3.
        d_i    = mean distance from training compound i to its k nearest
                 training neighbours (self excluded)
        D_AD   = mean(d) + Z * SD(d)
        query in-domain <=> its mean distance to its k nearest training
                            compounds <= D_AD
      k = 5, Z = 0.5.

Outputs (all in ../results/)
  01_AD_thresholds.csv                fitted boundaries and their training coverage
  01_AD_testset_Model1.csv            per-compound AD status, 78 held-out compounds
  01_AD_allnitro_Model2.csv           per-compound AD status, 239 Ames-tested compounds
  01_AD_performance.csv               performance in vs out of domain, 95% Wilson CIs
  01_AD_threshold_sensitivity.csv     coverage and performance across NN-sim cut-offs
  01_AD_casestudy.csv                 AD status of the four metformin case-study candidates
  01_AD_similarity_distribution.png
"""
import warnings; warnings.filterwarnings('ignore')
import os, joblib, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import (M1_DATA, M1_PKL, M2_DATA, M2_PKL, AMES, STUDY, RESULTS,
                    PUBCHEM, TEST, tanimoto_matrix, metrics_block, save)

K, Z = 5, 0.5
GRID = [0.6, 0.7, 0.8, 0.9]


def profile(TC, k, drop_self):
    S = np.sort(TC, axis=1)[:, ::-1]
    if drop_self:
        S = S[:, 1:]
    return (1.0 - S[:, :k]).mean(axis=1), S[:, 0]


def fit_ad(train_fp):
    TCtt = tanimoto_matrix(train_fp, train_fp)
    d_tr, nn_tr = profile(TCtt, K, drop_self=True)
    return dict(D_AD=float(d_tr.mean() + Z * d_tr.std(ddof=1)),
                T_nn=float(np.percentile(nn_tr, 5)), d_tr=d_tr, nn_tr=nn_tr)


def apply_ad(q_fp, train_fp):
    TC = tanimoto_matrix(q_fp, train_fp)
    d_q, nn_q = profile(TC, K, drop_self=False)
    return d_q, nn_q, TC


thr_rows, perf_rows, sens_rows = [], [], []
store = {}

for tag, data_path, pkl, is_analog_only in (
        ('Model 1', M1_DATA, M1_PKL, False),
        ('Model 2', M2_DATA, M2_PKL, True)):

    dat = pd.read_csv(data_path, low_memory=False)
    if is_analog_only:
        tr = dat[dat['Source'] == 'Psuedo']
        ames = pd.read_csv(AMES, low_memory=False)
        te = ames[ames['Nitro'] == 1].reset_index(drop=True)
        te_label = 'all 239 Ames-tested N-nitroso compounds'
    else:
        dat = dat[dat['Nitro'] == 1].reset_index(drop=True)
        tr = dat[dat['Fold'] != TEST]
        te = dat[dat['Fold'] == TEST].reset_index(drop=True)
        te_label = '78 held-out N-nitroso compounds'
    print('%s: train %d (real %d / analogs %d), evaluated on %s'
          % (tag, len(tr), (tr['Source'] != 'Psuedo').sum(),
             (tr['Source'] == 'Psuedo').sum(), te_label))

    TR = tr[PUBCHEM].to_numpy()
    ad = fit_ad(TR)
    d_q, nn_q, TC = apply_ad(te[PUBCHEM].to_numpy(), TR)
    mdl = joblib.load(pkl)
    pred = mdl.predict(te[PUBCHEM])
    prob = mdl.predict_proba(te[PUBCHEM])[:, 1]
    in_nn = nn_q >= ad['T_nn']
    in_knn = d_q <= ad['D_AD']
    nn_idx = TC.argmax(axis=1)

    thr_rows.append(dict(
        model=tag, evaluated_on=te_label, n_train=len(tr), k=K, Z=Z,
        T_nn_similarity=round(ad['T_nn'], 4), D_AD_kNN_distance=round(ad['D_AD'], 4),
        train_mean_kNN_dist=round(float(ad['d_tr'].mean()), 4),
        train_sd_kNN_dist=round(float(ad['d_tr'].std(ddof=1)), 4),
        train_frac_inside_NNsim=round(float((ad['nn_tr'] >= ad['T_nn']).mean()), 4),
        train_frac_inside_kNN=round(float((ad['d_tr'] <= ad['D_AD']).mean()), 4),
        query_frac_inside_NNsim=round(float(in_nn.mean()), 4),
        query_frac_inside_kNN=round(float(in_knn.mean()), 4)))

    out = pd.DataFrame(dict(
        CID=te['CID'].to_numpy(), CAS=te['CAS'].to_numpy(), SMILES=te['SMILES'].to_numpy(),
        Ames_result=te['Ames result'].to_numpy().astype(int),
        prediction=pred.astype(int), prob_positive=np.round(prob, 4),
        correct=(pred == te['Ames result'].to_numpy()).astype(int),
        NN_similarity=np.round(nn_q, 4), mean_dist_5NN=np.round(d_q, 4),
        NN_training_CID=tr['CID'].to_numpy()[nn_idx],
        NN_is_analog=(tr['Source'].to_numpy()[nn_idx] == 'Psuedo').astype(int),
        in_domain_NNsim=in_nn.astype(int), in_domain_kNN=in_knn.astype(int)))
    if is_analog_only:
        out.insert(3, 'held_out_test', (te['Fold'] == TEST).to_numpy().astype(int))
    save(out, '01_AD_%s_%s.csv' % ('allnitro' if is_analog_only else 'testset',
                                   tag.replace(' ', '')))

    y = te['Ames result'].to_numpy()
    for rule, mask in (('none (all compounds)', np.ones(len(te), bool)),
                       ('NN similarity >= %.3f' % ad['T_nn'], in_nn),
                       ('NN similarity <  %.3f' % ad['T_nn'], ~in_nn),
                       ('kNN density (in-domain)', in_knn),
                       ('kNN density (out-of-domain)', ~in_knn)):
        if mask.sum():
            r = metrics_block(y[mask], pred[mask], '%s | %s' % (tag, rule))
            r['coverage'] = round(float(mask.mean()), 4)
            perf_rows.append(r)

    for t in GRID + [round(ad['T_nn'], 4)]:
        m = nn_q >= t
        if m.sum() >= 5:
            r = metrics_block(y[m], pred[m], '%s | NN sim >= %.4g' % (tag, t))
            r['NN_sim_cutoff'] = t
            r['coverage'] = round(float(m.mean()), 4)
            sens_rows.append(r)

    store[tag] = dict(TR=TR, tr=tr, ad=ad, nn_q=nn_q)

save(pd.DataFrame(thr_rows), '01_AD_thresholds.csv')
save(pd.DataFrame(perf_rows), '01_AD_performance.csv')
save(pd.DataFrame(sens_rows), '01_AD_threshold_sensitivity.csv')

# ---------------------------------------------------------------- case study
cs = pd.read_csv(os.path.join(STUDY, '6.Retrosynthesis', 'Data.csv'), low_memory=False)
NAMES = {13238367: 'N-nitroso-2-methylaminobenzaldehyde', 6124: 'N-nitrosodimethylamine (NDMA)',
         108081: 'N-nitrosomethylamine', 172967686: '1-cyano-3-nitrosoguanidine'}
CATEG = {13238367: '1 (low)', 6124: '4 (high)', 108081: '3 (medium)', 172967686: '4 (high)'}
ames = pd.read_csv(AMES, low_memory=False)
rows = []
for j in range(len(cs)):
    cid = int(cs['CID'][j])
    rec = dict(CID=cid, compound=NAMES.get(cid, '?'), SMILES=cs['SMILES'][j],
               risk_category=CATEG.get(cid, '?'),
               Model1_prediction=int(cs['M1'][j]), Model2_prediction=int(cs['M2'][j]))
    hit = ames[(ames['CID'] == cid) & (ames['Nitro'] == 1)]
    rec['in_Ames_dataset'] = int(len(hit) > 0)
    rec['Ames_dataset_fold'] = ('test' if len(hit) and hit['Fold'].iloc[0] == TEST
                                else ('training' if len(hit) else 'not in dataset'))
    for tag in ('Model 1', 'Model 2'):
        s = store[tag]
        d_q, nn_q, TC = apply_ad(cs.loc[[j], PUBCHEM].to_numpy(), s['TR'])
        rec['%s_NN_similarity' % tag] = round(float(nn_q[0]), 4)
        rec['%s_NN_training_CID' % tag] = s['tr']['CID'].to_numpy()[int(TC.argmax())]
        rec['%s_mean_dist_5NN' % tag] = round(float(d_q[0]), 4)
        rec['%s_in_domain_NNsim' % tag] = int(nn_q[0] >= s['ad']['T_nn'])
        rec['%s_in_domain_kNN' % tag] = int(d_q[0] <= s['ad']['D_AD'])
    rows.append(rec)
cs_out = pd.DataFrame(rows)
save(cs_out, '01_AD_casestudy.csv')

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, tag in enumerate(('Model 1', 'Model 2')):
    s = store[tag]
    ax[a].hist(s['ad']['nn_tr'], bins=30, alpha=.55, density=True,
               label='training set (leave-one-out NN)')
    ax[a].hist(s['nn_q'], bins=30, alpha=.55, density=True, label='evaluated compounds')
    ax[a].axvline(s['ad']['T_nn'], color='k', ls='--', lw=1.2,
                  label='AD boundary (%.3f)' % s['ad']['T_nn'])
    ax[a].set_xlabel('nearest-neighbour Tanimoto similarity to training set')
    ax[a].set_ylabel('density'); ax[a].set_title(tag, fontsize=11); ax[a].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, '01_AD_similarity_distribution.png'), dpi=300)
print('  -> 01_AD_similarity_distribution.png')

pd.set_option('display.width', 200)
print('\n== thresholds ==\n', pd.DataFrame(thr_rows).to_string(index=False))
print('\n== in vs out of domain ==\n',
      pd.DataFrame(perf_rows)[['label', 'coverage', 'n', 'n_pos', 'n_neg', 'accuracy',
                               'sensitivity', 'specificity']].to_string(index=False))
print('\n== case study ==\n', cs_out[['compound', 'risk_category', 'Ames_dataset_fold',
                                     'Model 1_NN_similarity', 'Model 1_in_domain_NNsim',
                                     'Model 2_NN_similarity',
                                     'Model 2_in_domain_NNsim']].to_string(index=False))

# -*- coding: utf-8 -*-
"""External check against the Enhanced Ames Test (EAT), using EAT/EAT_nitrosamine_results.csv.

The manuscript models the standard OECD 471 endpoint and interprets it
asymmetrically: because the EAT is more stringent, a standard-Ames-positive
compound is assumed to stay positive under enhanced conditions, so a positive
prediction is actionable while a negative one is not evidence of safety.  That
is an argument, not a measurement.  This script measures it.

The 881-bit PubChem fingerprints are retrieved from the PubChem PUG REST
Fingerprint2D property, which decodes to exactly the CACTVS/PaDEL bit vector
used throughout the study (verified against Data_N.csv for every compound the
two sets share).  They are cached in results/10_eat_fingerprints.csv so the
analysis re-runs offline.

Outputs
  10_eat_provenance.csv       records vs unique compounds, source overlap, discordance
  10_eat_fingerprints.csv     cached fingerprints + validation flag
  10_eat_predictions.csv      per-compound EAT label, model calls, AD status
  10_eat_concordance.csv      concordance overall, by subclass and by AD status
"""
import warnings; warnings.filterwarnings('ignore')
import os, io, csv, time, base64, urllib.request, joblib, numpy as np, pandas as pd
from common import (STUDY, RESULTS, AMES, M1_DATA, M1_PKL, M2_DATA, M2_PKL,
                    PUBCHEM, TEST, tanimoto_matrix, metrics_block, wilson, save)

from common import EAT
CACHE = os.path.join(RESULTS, '10_eat_fingerprints.csv')
K, Z = 5, 0.5


def decode(b64):
    raw = base64.b64decode(b64)[4:]          # drop the 4-byte bit-length prefix
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:881]


def pubchem_fp_batch(cids, chunk=25):
    """Fetch Fingerprint2D for many CIDs, in chunks, with exponential back-off."""
    got = {}
    for i in range(0, len(cids), chunk):
        part = cids[i:i + chunk]
        url = ('https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/%s/'
               'property/Fingerprint2D/CSV' % ','.join(str(c) for c in part))
        for attempt in range(6):
            try:
                txt = urllib.request.urlopen(url, timeout=60).read().decode()
                rd = csv.DictReader(io.StringIO(txt))
                for row in rd:
                    got[int(row['CID'])] = decode(row['Fingerprint2D'].strip('"'))
                break
            except Exception as exc:
                wait = 2 ** attempt
                if attempt == 5:
                    print('  chunk starting at CID %s failed: %s' % (part[0], exc))
                else:
                    time.sleep(wait)
        time.sleep(0.6)                      # PubChem asks for <= 5 requests/second
    missing = [c for c in cids if c not in got]
    for cid in missing:                      # one more try, one compound at a time
        for attempt in range(6):
            try:
                url = ('https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/%d/'
                       'property/Fingerprint2D/TXT' % cid)
                got[cid] = decode(urllib.request.urlopen(url, timeout=60).read().decode().strip())
                break
            except Exception as exc:
                if attempt == 5:
                    print('  CID %d unavailable: %s' % (cid, exc))
                else:
                    time.sleep(2 ** attempt)
        time.sleep(0.6)
    return got


raw = pd.read_csv(EAT)
raw['PubChem_CID'] = pd.to_numeric(raw['PubChem_CID'], errors='coerce')
raw['source'] = raw['Data_Source'].str.split(',').str[0]
if 'Assay_Type' not in raw:
    raw['Assay_Type'] = 'Enhanced Ames Test'

# --- provenance audit: the three source papers overlap ----------------------
n_records = len(raw)
n_unique = raw['PubChem_CID'].nunique()
n_eval = raw.dropna(subset=['EAT_Result_Binary'])['PubChem_CID'].nunique()
disc = raw.groupby('PubChem_CID')['EAT_Result_Binary'].nunique(dropna=False)
prov = [dict(item='records in EAT_nitrosamine_results.csv', value=n_records),
        dict(item='unique compounds (by PubChem CID / InChIKey)', value=n_unique),
        dict(item='unique compounds with an evaluable binary result', value=n_eval),
        dict(item='compounds with discordant results between sources',
             value=int((disc > 1).sum())),
        dict(item='records from an Enhanced Ames Test',
             value=int((raw['Assay_Type'] == 'Enhanced Ames Test').sum())),
        dict(item='records from another bacterial assay',
             value=int((raw['Assay_Type'] != 'Enhanced Ames Test').sum()))]
for s_ in sorted(raw['source'].unique()):
    prov.append(dict(item='records from %s' % s_, value=int((raw['source'] == s_).sum())))
srcs = sorted(raw['source'].unique())
piv = raw.pivot_table(index='PubChem_CID', columns='source', values='EAT_Result_Binary',
                      aggfunc='size', fill_value=0)
for i, a in enumerate(srcs):
    for b in srcs[i + 1:]:
        prov.append(dict(item='compounds shared by %s and %s' % (a, b),
                         value=int(((piv[a] > 0) & (piv[b] > 0)).sum())))
save(pd.DataFrame(prov), '10_eat_provenance.csv')
print(pd.DataFrame(prov).to_string(index=False))

e = raw[raw['PubChem_CID'].notna() & raw['EAT_Result_Binary'].notna()].copy()
e['PubChem_CID'] = e['PubChem_CID'].astype(int)
e['n_sources'] = e.groupby('PubChem_CID')['PubChem_CID'].transform('size')
e = e.drop_duplicates(subset='PubChem_CID', keep='first').reset_index(drop=True)
print('\nEAT compounds with a CID and an evaluable binary result: %d unique' % len(e))

if os.path.exists(CACHE) and len(pd.read_csv(CACHE)) == len(e):
    fps = pd.read_csv(CACHE)
    print('using cached fingerprints (%d compounds)' % len(fps))
else:
    got = pubchem_fp_batch([int(c) for c in e['PubChem_CID']])
    fps = pd.DataFrame([[c] + list(v) for c, v in sorted(got.items())],
                       columns=['CID'] + PUBCHEM)
    save(fps, '10_eat_fingerprints.csv')
    if len(fps) != len(e):
        raise SystemExit('only %d of %d fingerprints retrieved - re-run to complete the cache'
                         % (len(fps), len(e)))

# ---- validate the retrieved bits against the study's own PaDEL fingerprints
ames = pd.read_csv(AMES, low_memory=False)
shared = ames[ames['CID'].isin(fps['CID'])]
ok = mismatch = 0
for _, r in shared.iterrows():
    a = fps[fps['CID'] == r['CID']][PUBCHEM].to_numpy()[0]
    b = r[PUBCHEM].to_numpy().astype(int)
    ok += int((a == b).all()); mismatch += int(not (a == b).all())
print('fingerprint validation against Data_N.csv: %d identical, %d mismatched' % (ok, mismatch))

d = e.merge(fps, left_on='PubChem_CID', right_on='CID', how='inner')
X = d[PUBCHEM].to_numpy()
y_eat = d['EAT_Result_Binary'].to_numpy().astype(int)

# ---- applicability domain, same rule as 01_applicability_domain.py
def fit_T(train_fp):
    TC = tanimoto_matrix(train_fp, train_fp)
    S = np.sort(TC, axis=1)[:, ::-1][:, 1:]
    return float(np.percentile(S[:, 0], 5))


tr1 = pd.read_csv(M1_DATA, low_memory=False)
tr1 = tr1[(tr1['Nitro'] == 1) & (tr1['Fold'] != TEST)]
tr2 = pd.read_csv(M2_DATA, low_memory=False)
tr2 = tr2[tr2['Source'] == 'Psuedo']

out = d[['PubChem_CID', 'CAS_RN', 'Chemical_Name', 'Classification', 'Assay_Type',
         'EAT_Result_Binary', 'EAT_Result_Reported', 'Data_Source', 'n_sources']].copy()
out['in_Ames_training_data'] = out['PubChem_CID'].isin(
    ames.loc[(ames['Nitro'] == 1) & (ames['Fold'] != TEST), 'CID']).astype(int)
out['in_Ames_test_set'] = out['PubChem_CID'].isin(
    ames.loc[(ames['Nitro'] == 1) & (ames['Fold'] == TEST), 'CID']).astype(int)

for tag, tr, pkl in (('Model1', tr1, M1_PKL), ('Model2', tr2, M2_PKL)):
    T = fit_T(tr[PUBCHEM].to_numpy())
    TC = tanimoto_matrix(X, tr[PUBCHEM].to_numpy())
    out['%s_prediction' % tag] = joblib.load(pkl).predict(d[PUBCHEM]).astype(int)
    out['%s_NN_similarity' % tag] = np.round(TC.max(axis=1), 4)
    out['%s_in_domain' % tag] = (TC.max(axis=1) >= T).astype(int)
save(out, '10_eat_predictions.csv')

# ---- concordance ----------------------------------------------------------
rows = []
eat_only = (out['Assay_Type'] == 'Enhanced Ames Test').to_numpy()
external = ((out['in_Ames_training_data'] == 0) & (out['in_Ames_test_set'] == 0)).to_numpy()
subsets = [('all compounds', np.ones(len(out), bool)),
           ('Enhanced Ames Test only', eat_only),
           ('external only (not in the Ames dataset)', external),
           ('external, Enhanced Ames Test only', external & eat_only),
           ('nitrosamines', (out['Classification'] == 'Nitrosamine').to_numpy()),
           ('NDSRIs', (out['Classification'] == 'NDSRI').to_numpy())]
for tag in ('Model1', 'Model2'):
    pred = out['%s_prediction' % tag].to_numpy()
    subsets_t = subsets + [('%s in-domain' % tag, out['%s_in_domain' % tag].to_numpy() == 1),
                           ('%s out-of-domain' % tag, out['%s_in_domain' % tag].to_numpy() == 0)]
    for name, m in subsets_t:
        if m.sum() < 3:
            continue
        r = metrics_block(y_eat[m], pred[m], '%s vs EAT | %s' % (tag, name))
        # the load-bearing quantity for the asymmetric-use argument
        ppv, lo, hi = wilson(r['TP'], r['TP'] + r['FP']) if (r['TP'] + r['FP']) else (np.nan,) * 3
        r['PPV_vs_EAT'] = round(ppv, 4) if r['TP'] + r['FP'] else None
        r['PPV_lo'] = round(lo, 4) if r['TP'] + r['FP'] else None
        r['PPV_hi'] = round(hi, 4) if r['TP'] + r['FP'] else None
        rows.append(r)
conc = pd.DataFrame(rows)
save(conc, '10_eat_concordance.csv')

pd.set_option('display.width', 230)
print('\n', conc[['label', 'n', 'n_pos', 'n_neg', 'TP', 'FN', 'TN', 'FP', 'accuracy',
                  'sensitivity', 'specificity', 'PPV_vs_EAT', 'PPV_lo',
                  'PPV_hi']].to_string(index=False))
print('\nEAT-positive compounds called positive by Model 1: %d of %d'
      % (((y_eat == 1) & (out['Model1_prediction'] == 1)).sum(), (y_eat == 1).sum()))
print('NDSRI in-domain rate, Model 1: %d of %d'
      % (out.loc[out['Classification'] == 'NDSRI', 'Model1_in_domain'].sum(),
         (out['Classification'] == 'NDSRI').sum()))

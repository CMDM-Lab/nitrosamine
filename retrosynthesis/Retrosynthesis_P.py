# -*- coding: utf-8 -*-
"""
Created on Fri Oct  4 03:11:49 2024

@author: JR
"""

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
import joblib
from padelpy import from_smiles

np.random.seed(0)

Log = open('Retrosynthesis_Pg-Log.txt', 'w')
Log.write('Log for Retrosynthesis_P\n\n')



fingerprint_Pub = []
for i in range(881):           
    fingerprint_Pub.append('PubchemFP' + str(i) )

'''
CID: 13238367, SMILES: CN(C1=CC=C(C=C1)C=O)N=O
CID: 6124, SMILES: CN(C)N=O
CID: 108081, SMILES: CNN=O
CID: 172967686, SMILES: C(#N)N=C(N)NN=O
'''


Data = {'CID' : [13238367, 6124, 108081, 172967686],
        'SMILES' : ['CN(C1=CC=C(C=C1)C=O)N=O', 
                    'CN(C)N=O',
                    'CNN=O',
                    'C(#N)N=C(N)NN=O']
        }

Data = pd.DataFrame(Data)

List1 = []
List2 = []
for i in tqdm(range(len(Data) )): #len(Data)
    try:
        Fingerprints = from_smiles(Data['SMILES'][i], fingerprints=True, descriptors=False)

        Fingerprints.update({'CID': Data['CID'][i]})
        Fingerprints.update({'SMILES': Data['SMILES'][i]})           
        
        List1.append(Fingerprints)
        
    except:
        List2.append(i)        
   

Fingerprint = pd.DataFrame(List1)
Fingerprint = Fingerprint.set_index('SMILES')
Fingerprint = Fingerprint.reset_index()
Fingerprint = Fingerprint.set_index('CID')
Fingerprint = Fingerprint.reset_index()


Fingerprint.insert(2, 'M1', np.ones(len(Fingerprint))*-1 )
Fingerprint.insert(3, 'M2', np.ones(len(Fingerprint))*-1 )


clf = joblib.load('Data_N_PsuedoData_0.65_Pubchem_model.pkl')
Fingerprint.loc[:, 'M1'] = clf.predict(Fingerprint.loc[:, fingerprint_Pub])[:]
clf = joblib.load('Data_N_PsuedoData_Tc0.7_Pubchem_model.pkl')
Fingerprint.loc[:, 'M2'] = clf.predict(Fingerprint.loc[:, fingerprint_Pub])[:]

Fingerprint = Fingerprint.set_index('CID')
Fingerprint.to_csv('Data.csv')
#--------------------------------
print('\n\n---------Done--------')
Log.write('\n\n---------Done---------')
Log.close()





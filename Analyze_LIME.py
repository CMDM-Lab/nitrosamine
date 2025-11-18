# -*- coding: utf-8 -*-
"""
Created on Fri Oct  4 03:11:49 2024

@author: JR
"""

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
import joblib
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
import warnings
warnings.filterwarnings('ignore')

np.random.seed(0)

Log = open('Analyze_LIME-Log.txt', 'w')
Log.write('Log for LIME\n\n')

fingerprint_All = []
fingerprint_Pub = []
for i in range(22):
    fingerprint_All.append('FDA' + str(i) )
for i in range(881):           
    fingerprint_All.append('PubchemFP' + str(i) )
    fingerprint_Pub.append('PubchemFP' + str(i) )

def drawChem(smiles, file_name):
    mol = Chem.MolFromSmiles(smiles)

    d2d = rdMolDraw2D.MolDraw2DCairo(800, 800)
    
    s = d2d.drawOptions()
    s.addAtomIndices = True
    s.bondLineWidth = 6
    
    d2d.DrawMolecule(mol)
    d2d.FinishDrawing()
    png_data = d2d.GetDrawingText()

    with open(file_name + '.png', 'wb') as png_file:
        png_file.write(png_data)

Data = pd.read_csv('NitroNeg.csv')

List = []
for i in range(len(Data) ):
    if Data['Ames result'][i] == 0:
        List.append(i)
    

Data_N = pd.DataFrame.copy(Data.loc[List])
Data_N = Data_N.reset_index()
Data_N = Data_N.drop(columns='index')

Data_N.insert(3, 'M1', np.ones(len(Data_N))*-1 )
Data_N.insert(4, 'M2', np.ones(len(Data_N))*-1 )


clf = joblib.load('Data_N_PsuedoData_0.65_Pubchem_model.pkl')
Data_N.loc[:, 'M1'] = clf.predict(Data_N.loc[:, fingerprint_Pub])[:]
clf = joblib.load('Data_N_PsuedoData_Tc0.7_Pubchem_model.pkl')
Data_N.loc[:, 'M2'] = clf.predict(Data_N.loc[:, fingerprint_Pub])[:]

Data_N = Data_N.sort_values(by=['M2'], ascending=False)
Data_N = Data_N.reset_index()
Data_N = Data_N.drop(columns='index')

def LIME(CP, FP, Nun, M, mod):
    
    names = str(CP['CID'])
    if names == str(-1): names =str(CP['CAS'])
    Log.write('\n\n### CID: ' + names +'  =================\n')
    Log.write(M + '_Predict: ' + str(CP[M]) + '\n\n')

    CP1 = np.array(CP[FP]).reshape(1, -1).astype(int)
    Compound_1 = np.repeat(CP1, Nun , axis=0)

    for i in range(1,len(Compound_1) ):
        change_Nun = np.random.randint(1, int(len(FP)/2), size=1)
        change_Posit = np.random.choice(len(FP), change_Nun, replace=False)
        change_Posit = np.sort(change_Posit)
        for p in change_Posit:
            if Compound_1[i][p] == 1:
                Compound_1[i][p] = 0
            elif Compound_1[i][p] == 0:
                Compound_1[i][p] = 1
            else:
                print('Error')
    
    Compound_A = np.sum(Compound_1, axis=1)

    Compound_2 = np.repeat(CP1, Nun , axis=0)
    Compound_B = np.sum(Compound_2, axis=1)

    Compound_C = Compound_1*Compound_2
    Compound_C = np.sum(Compound_C, axis=1)

    TC = Compound_C / (Compound_A + Compound_B - Compound_C)

    Compound = pd.DataFrame(Compound_1)
    for i in range(len(FP) ):
        Compound = Compound.rename(columns={i:FP[i]})

    Compound.insert(0, 'Predict', np.ones(len(Compound))*-1 )
    Compound.insert(1, 'Tc', np.ones(len(Compound))*-1 )
    Compound.loc[:, 'Tc'] = TC[:]
    clf = joblib.load(mod)
    Compound.loc[:, 'Predict'] = clf.predict(Compound.loc[:, FP])[:]
    
    Log.write('------ Tc ------\n')
    Log.write('mean of Tc: ' + str(Compound['Tc'].mean()) +'\n')
    Log.write('median of Tc: ' + str(Compound['Tc'].median()) +'\n')
    Log.write('max of Tc: ' + str(Compound['Tc'].max()) +'\n')
    Log.write('min of Tc: ' + str(Compound['Tc'].min()) +'\n')
    Log.write('\n------ Predict ------\n')
    Log.write(str( Compound['Predict'].value_counts()) +'\n')

    LIME = LogisticRegression(random_state=0).fit(Compound[FP], 
                                                  Compound['Predict'], 
                                                  sample_weight=Compound['Tc'])
    
    Coef = LIME.coef_.flatten()

    Score = {'FP': FP,
             'SMILES': CP[FP],
             'Coef': Coef,
             }
    Score = pd.DataFrame(Score)
    Score = Score.set_index('FP')
    Score.to_csv(str(M) + '-CID-' + names + '.csv')
    

print('### Data Ames Neg to LIME')
Log.write('\n\n================= Data Ames Neg to LIME, M2 model=================\n')
for i in tqdm(range(len(Data_N) ) ):
    LIME(Data_N.iloc[i, :], fingerprint_Pub, 100000, 'M2',
         'Data_N_PsuedoData_Tc0.7_Pubchem_model.pkl')

Log.write('\n\n================= Data Ames Neg to LIME, M1 model=================\n')
for i in tqdm(range(len(Data_N) ) ):
    LIME(Data_N.iloc[i, :], fingerprint_Pub, 100000, 'M1',
         'Data_N_PsuedoData_0.65_Pubchem_model.pkl')

Data_N = Data_N.set_index('CID')
Data_N.to_csv('AmesNeg.csv')

print('\n\n---------Done--------')
Log.write('\n\n---------Done---------')
Log.close()

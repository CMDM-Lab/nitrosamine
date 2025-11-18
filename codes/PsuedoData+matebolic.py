# -*- coding: utf-8 -*-
"""
Created on Thu Sep 19 23:30:32 2024

@author: JR
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

TC_TH = 0.8

Log = open('PsuedoData+matebolic-Log.txt', 'w')
Log.write('Log for PsuedoData Cut '+ str(TC_TH) +'\n')

Data_1 = pd.read_csv('Data_N.csv')
Data_2 = pd.read_csv('PsuedoData.csv')

Data_1.insert(0, 'All', np.ones(len(Data_1))*-1 )
Data_2.insert(0, 'All', np.ones(len(Data_2))*-1 )

Log.write('----- Raw Data_N -----\n')
Log.write('Total: ' + str(len(Data_2) ) + '\n')
Log.write('Ames Pos\n')
Log.write(str(Data_1.loc[Data_1['Ames result'] == 1, 'Fold'].value_counts()) + '\n\n')
Log.write('Ames Neg\n')
Log.write(str(Data_1.loc[Data_1['Ames result'] == 0, 'Fold'].value_counts()) + '\n\n')

Log.write('----- Psuedo Data -----\n')
Log.write('Total: ' + str(len(Data_2) ) + '\n')
Log.write(str(Data_2['Label'].value_counts()) + '\n\n')

Log.write('--------------------\n\n\n')

All = []
FDA = []
for i in range(22):
    FDA.append('FDA' + str(i) )
    All.append('FDA' + str(i) )

Pubchem = []
for i in range(881):
    Pubchem.append('PubchemFP' + str(i) )
    All.append('PubchemFP' + str(i) )

Data_1['All'] = Data_1['All'].astype(str) 
Data_2['All'] = Data_2['All'].astype(str)

def FP2STR(pf):
    pfstr = ''
    for i in range(len(pf)):
        pfstr = pfstr + str(int(pf.iloc[i]) )
    return pfstr

print('Data_N fingerprint to string')
for i in tqdm(range(len(Data_1) )):
    Data_1.loc[i, 'All'] = FP2STR(Data_1.loc[i, All])
print('Psuedo Data fingerprint to string')
for i in tqdm(range(len(Data_2) )):
    Data_2.loc[i, 'All'] = FP2STR(Data_2.loc[i, All])

print('Repeat')

List = []
for i in tqdm(range(len(Data_2) ) ):
    for j in range(len(Data_1) ):
        if Data_1['Nitro'][j] == 1:
            if Data_2['All'][i] == Data_1['All'][j]:
                List.append(i)

Log.write('\n\n###  PsuedosFP same as AmesDataFP: ' + str(len(List) ) + '\n')

Data_2 = Data_2.drop(index=List)
Data_2 = Data_2.reset_index()
Data_2 = Data_2.drop(columns='index')

Log.write('Psuedo Data affer drop out repeat Psuedo Data\n')
Log.write('Total: ' + str(len(Data_2) ) + '\n')
Log.write(str(Data_2['Label'].value_counts()) + '\n\n')

print('Get max Tc value of psuedo data')

Data_2_N = pd.DataFrame.copy(Data_2.loc[Data_2['Label'] == 0] )
Data_2_N = Data_2_N.reset_index()
Data_2_N = Data_2_N.drop(columns='index')

List = []
for i in range(len(Data_1) ):
    if Data_1['Nitro'][i] == 1 and Data_1['Ames result'][i] == 0:
        if Data_1['Fold'][i] == 2 or Data_1['Fold'][i] == 3:
            List.append(i)

Amp_List_2 = np.array([])
Amp_List_2_TC = np.array([])
Amp_List_3 = np.array([])
Amp_List_3_TC = np.array([])

for i in tqdm(range(len(List) ) ):

    Compound_1 = np.array(Data_1.loc[List[i], All]).reshape(1, -1).astype(int)
    Compound_1 = np.repeat(Compound_1, len(Data_2_N) , axis=0)
    Compound_A = np.sum(Compound_1, axis=1)

    Compound_2 = Data_2_N.loc[:, All]
    Compound_2 = np.array(Compound_2).astype(int)
    Compound_B = np.sum(Compound_2, axis=1)

    Compound_C = Compound_1*Compound_2
    Compound_C = np.sum(Compound_C, axis=1)

    TC = Compound_C / (Compound_A + Compound_B - Compound_C)
    TC_sort = np.argsort(TC)[::-1]
    if Data_1.loc[List[i], 'Fold'] == 2:
        Amp_List_2 = np.concatenate((Amp_List_2, TC_sort[:10]), axis=0)
        Amp_List_2_TC = np.concatenate((Amp_List_2_TC, TC[TC_sort[:10]] ), axis=0)
        
    elif Data_1.loc[List[i], 'Fold'] == 3:
        Amp_List_3 = np.concatenate((Amp_List_3, TC_sort[:10]), axis=0)
        Amp_List_3_TC = np.concatenate((Amp_List_3_TC, TC[TC_sort[:10]] ), axis=0)

Amp_List_2_F = np.delete(Amp_List_2, np.where(Amp_List_2_TC<TC_TH) ) 
Amp_List_3_F = np.delete(Amp_List_3, np.where(Amp_List_2_TC<TC_TH) ) 

Log.write('### Psuedo part\n')
Log.write('Fold 1\n')
Log.write('Number: ' + str(len(Amp_List_2_F) ) + '\n')
Log.write('Number (no repeat): ' + str(len(np.unique(Amp_List_2_F)) ) + '\n')
Log.write('Fold 2\n')
Log.write('Number: ' + str(len(Amp_List_3_F) ) + '\n')
Log.write('Number (no repeat): ' + str(len(np.unique(Amp_List_3_F)) ) + '\n')


Amp_List = np.concatenate((Amp_List_3_F, Amp_List_2_F), axis=0)

Log.write('\nTotal: ' + str(len(Amp_List) ) + '\n')
Log.write('Total (no repeat): ' + str(len(np.unique(Amp_List) ) ) + '\n')

print('Merge data')
Data_2_N = Data_2_N.drop(columns={'mw', 'Fold'})
Data_2_N = Data_2_N.rename(columns={'Label': 'Ames result'})
Data_2_N.insert(2 , 'CAS', np.ones(len(Data_2_N) )*-1 )
Data_2_N.insert(4 , 'Fold', np.ones(len(Data_2_N) )*-1 )
Data_2_N.insert(6 , 'Nitro', np.ones(len(Data_2_N) ) )

List = ['Psuedo']
for i in range(len(Data_2_N)-1 ): List.append('Psuedo')
Data_2_N.insert(7 , 'Source', List )

Data_2_N.loc[Amp_List_2_F, 'Fold'] = 2
Data_2_N.loc[Amp_List_3_F, 'Fold'] = 3

List = []
for i in tqdm(range(len(Data_2_N) )):
    if Data_2_N['Fold'][i] == -1:
        List.append(i)

Data_2_N = Data_2_N.drop(index=List)

Data = pd.concat([Data_1, Data_2_N],ignore_index=True)
Data = Data.drop(columns={'All'})

Log.write('\n----- New Data_N -----\n\n')
Log.write('Total: ' + str(len(Data) ) + '\n')
Log.write('non-Nitrosamines\n')
Log.write('Ames Pos\n')
Log.write(str(Data.loc[(Data['Ames result'] == 1) & (Data['Nitro'] == 0), 'Fold'].value_counts()) + '\n\n')
Log.write('Ames Neg\n')
Log.write(str(Data.loc[(Data['Ames result'] == 0) & (Data['Nitro'] == 0), 'Fold'].value_counts()) + '\n\n')

Log.write('Nitrosamines\n')
Log.write('Ames Pos\n')
Log.write(str(Data.loc[(Data['Ames result'] == 1) & (Data['Nitro'] == 1), 'Fold'].value_counts()) + '\n\n')
Log.write('Ames Neg\n')
Log.write(str(Data.loc[(Data['Ames result'] == 0) & (Data['Nitro'] == 1), 'Fold'].value_counts()) + '\n\n')

Data = Data.set_index('CID')
Data.to_csv('Data_N_PsuedoData+matebolic.csv')

print('\n\n---------Done--------')
Log.write('\n\n---------Done---------')
Log.close()

# -*- coding: utf-8 -*-
"""
Created on Sun Apr  7 20:48:53 2024

@author: JR
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

np.random.seed(0)

Log = open('Oversampling-log.txt', 'w')
Log.write('Log for Oversampling the "Data_N" data set\n\n')

Data = pd.read_csv('Data_N.csv')
Data.insert(7, 'Oversampling', np.zeros(len(Data)))

List1 = []
List2 = []
print('\nOversampling')
for i in tqdm(range(len(Data) )):
    if Data['Nitro'][i] == 1 and Data['Ames result'][i] == 0: 
        if Data['Fold'][i] == 2:
            List1.append(i)
        elif Data['Fold'][i] == 3:
            List2.append(i)

OverS1 = pd.DataFrame.copy(Data.iloc[List1, :])
OverS1['Oversampling'] = 1
OverS2 = pd.DataFrame.copy(Data.iloc[List2, :])
OverS2['Oversampling'] = 1

Data_N = pd.DataFrame.copy(Data)

for i in range(9):
    Data_N = pd.concat([Data_N, OverS1])

for i in range(10):
    Data_N = pd.concat([Data_N, OverS2])   
    
Data_N = Data_N.reset_index()
Data_N = Data_N.drop(columns='index')

def report(N, A, Cate):
    Log.write('\n' + Cate + '\n')
    D = Data_N[(Data_N['Nitro'] == N) & (Data_N['Ames result'] == A)]
    Log.write('Test: ' + str(len(D[D['Fold'] == 1])) + '\n')
    Log.write('fold-1 : ' + str(len(D[D['Fold'] == 2]))  + '\n')
    Log.write('fold-1 (Repeat): ' + str(len(D[(D['Fold'] == 2) & ((D['Oversampling'] == 1))] )) + '\n')
    Log.write('fold-2 : ' + str(len(D[D['Fold'] == 3]))  + '\n')
    Log.write('fold-2 (Repeat): ' + str(len(D[(D['Fold'] == 3) & ((D['Oversampling'] == 1))] )) + '\n')
    
report(0, 0, 'Ames Neg non-Nitrosamines')
report(0, 1, 'Ames Pos non-Nitrosamines')
report(1, 0, 'Ames Neg Nitrosamines')
report(1, 1, 'Ames Pos Nitrosamines')

Data_N = Data_N.set_index('CID')
Data_N.to_csv('Data_N_Oversampling.csv')

print('\n\n---------Done--------')
Log.write('\n\n---------Done---------')
Log.close()
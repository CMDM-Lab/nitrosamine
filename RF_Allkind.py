# -*- coding: utf-8 -*-
"""
Created on Sun Jun  2 02:34:55 2024

@author: JR
"""

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
import matplotlib.pyplot as plt
import joblib
import warnings
warnings.filterwarnings('ignore')

file = 'Data_N_PsuedoData+matebolic'
InputFP = 'All' 
Data = pd.read_csv(file + '.csv')

Log = open(file + '_' + InputFP + '_RF-Log.txt', 'w')
Log.write('Log for Traininng model\n')
Log.write('Training Data info\n')
Log.write('File: ' + file +'\n')
Log.write('fingerprint: ' + InputFP +'\n')
Log.write('---------------------------------------\n\n')


list1 = []
list2 = []
list3 = []

for i in range(len(Data)):
    if Data['Fold'][i] == 1:
        list1.append(i)
    elif Data['Fold'][i] == 2:
        list2.append(i)
    elif Data['Fold'][i] == 3:
        list3.append(i)
    else:
        print('Error: ' + str(i) )


def Input(In):
    fingerprint = []
    if In == 'CPCA':
        for i in range(22):
            fingerprint.append('FDA' + str(i) )
    elif In == 'Pubchem':
        for i in range(881):
            fingerprint.append('PubchemFP' + str(i) )
    elif In == 'All':
        for i in range(22):
            fingerprint.append('FDA' + str(i) )
        for i in range(881):           
            fingerprint.append('PubchemFP' + str(i) )
    else:
        print('fingerprint list Error !!')
    return fingerprint

data_test = pd.DataFrame.copy(Data.iloc[list1, :])
data_train = pd.DataFrame.copy(Data)
data_train = data_train.drop(index=list1)
data_f1 = pd.DataFrame.copy(Data.iloc[list2, :])
data_f2 = pd.DataFrame.copy(Data.iloc[list3, :])


def RF(md):
    clf = RandomForestClassifier(max_depth = int(md), n_estimators = 100, criterion="gini",
                                 n_jobs=-1)    
    clf.fit(train.loc[:, Fingerprint], train.loc[:, 'Ames result'])

    predict = clf.predict(train.loc[train['Nitro'] == 0, Fingerprint])    
    recall0_0_T = float(metrics.classification_report(train.loc[train['Nitro'] == 0, 'Ames result'], predict, digits = 5)[81:88])
    recall1_0_T = float(metrics.classification_report(train.loc[train['Nitro'] == 0, 'Ames result'], predict, digits = 5)[135:142])
 
    predict = clf.predict(train.loc[train['Nitro'] == 1, Fingerprint])    
    recall0_1_T = float(metrics.classification_report(train.loc[train['Nitro'] == 1, 'Ames result'], predict, digits = 5)[81:88])
    recall1_1_T = float(metrics.classification_report(train.loc[train['Nitro'] == 1, 'Ames result'], predict, digits = 5)[135:142])

    predict = clf.predict(test.loc[test['Nitro'] == 0, Fingerprint])    
    recall0_0 = float(metrics.classification_report(test.loc[test['Nitro'] == 0, 'Ames result'], predict, digits = 5)[81:88])
    recall1_0 = float(metrics.classification_report(test.loc[test['Nitro'] == 0, 'Ames result'], predict, digits = 5)[135:142])
   
    predict = clf.predict(test.loc[test['Nitro'] == 1, Fingerprint])    
    recall0_1 = float(metrics.classification_report(test.loc[test['Nitro'] == 1, 'Ames result'], predict, digits = 5)[81:88])
    recall1_1 = float(metrics.classification_report(test.loc[test['Nitro'] == 1, 'Ames result'], predict, digits = 5)[135:142])
    
    return recall0_0_T, recall1_0_T, recall0_1_T, recall1_1_T, recall0_0, recall1_0, recall0_1, recall1_1

def TT(fold):
    Re = np.zeros(10*50).reshape(10,50)
    j = -1
    print('\n----- ' + fold + ' start RF -----')
    for i in tqdm(range(1,101, 2)):
        j += 1
        Re[0, j] = i
        temp = RF(i)
        Re[1, j] = temp[0]
        Re[2, j] = temp[1]
        Re[3, j] = temp[2]
        Re[4, j] = temp[3]
        Re[5, j] = temp[4]
        Re[6, j] = temp[5]
        Re[7, j] = temp[6]
        Re[8, j] = temp[7]
        Re[9, j] = (Re[7, j]+Re[8, j])/2
    
    np.savetxt(fold + 'test.txt', Re)
    
    plt.figure(figsize=(21, 10))
    plt.plot(Re[0,:], Re[3,:],
             Re[0,:], Re[4,:],
             Re[0,:], Re[7,:],
             Re[0,:], Re[8,:],
             Re[0,:], Re[9,:],
             linewidth=5)
    plt.title(fold + 'Validation (Nitrosamines)', fontsize=45)
    plt.xlabel('max_depth', fontsize=30)
    plt.ylabel('Sensitivity/Specificity', fontsize=30)
    plt.legend(['Traing-Specificity', 'Traing-Sensitivity',
                'Test-Specificity', 'Test-Sensitivity',
                'Score'],fontsize=25)
    plt.grid()
    plt.xticks(fontsize=30)
    plt.yticks(fontsize=30)
    plt.savefig(fold + 'test.png')
    plt.show()
    plt.close()

Fingerprint = Input(InputFP)

train = data_f1
test = data_f2
TT(file + '_' + InputFP + '_Fold_1_')

train = data_f2
test = data_f1
TT(file + '_' + InputFP + '_Fold_2_')

print('Calculate best parameter')
F1_parameter = np.loadtxt(file + '_' + InputFP + '_Fold_1_test.txt')
F2_parameter = np.loadtxt(file + '_' + InputFP + '_Fold_2_test.txt')

F1_best_Score = max(F1_parameter[9,:])
F2_best_Score = max(F2_parameter[9,:])

F1_best_parameter = F1_parameter[0, np.where(F1_parameter[9,:]==F1_best_Score)[0] ].flatten()[0]
F2_best_parameter = F2_parameter[0, np.where(F2_parameter[9,:]==F2_best_Score)[0] ].flatten()[0]

Log.write('### Training result\n\n')
Log.write('Fold 1 best score: ' + str(F1_best_Score) + '\n')
Log.write('Fold 1 best parameter: ' + str(int(F1_best_parameter)) + '\n')
Log.write('Fold 2 best score: ' + str(F2_best_Score) + '\n')
Log.write('Fold 2 best parameter: ' + str(int(F2_best_parameter)) + '\n')

Parameter = int( np.ceil( (F1_best_parameter+F2_best_parameter)/2 ))
Log.write('Best parameter: ' + str(Parameter) + '\n')

Log.write('---------------------------------------\n\n')

train_X = data_train.loc[:, Fingerprint]
train_Y = data_train.loc[:, 'Ames result']
test_X = data_test.loc[:, Fingerprint]
test_Y = data_test.loc[:, 'Ames result']


clf = RandomForestClassifier(max_depth = int(Parameter), n_estimators = 100, criterion="gini",
                             n_jobs=-1)    

clf.fit(train_X, train_Y)
joblib.dump(clf, file + '_' + InputFP + "_model.pkl") 

Log.write('### Training' + '\n')

Log.write('\n# non-Nitrosamines' + '\n')
predict = clf.predict(data_train.loc[data_train['Nitro'] == 0, Fingerprint])
Log.write(metrics.classification_report(data_train.loc[data_train['Nitro'] == 0, 'Ames result'], predict, target_names=['Neg', 'Pos'], digits = 5) + '\n') 

Log.write('\n# Nitrosamines' + '\n')
predict = clf.predict(data_train.loc[data_train['Nitro'] == 1, Fingerprint])
Log.write(metrics.classification_report(data_train.loc[data_train['Nitro'] == 1, 'Ames result'], predict, target_names=['Neg', 'Pos'], digits = 5) + '\n') 

Log.write('\n### Test' + '\n')

Log.write('\n# non-Nitrosamines' + '\n')
predict = clf.predict(data_test.loc[data_test['Nitro'] == 0, Fingerprint])
Log.write(metrics.classification_report(data_test.loc[data_test['Nitro'] == 0, 'Ames result'], predict, target_names=['Neg', 'Pos'], digits = 5) + '\n') 

Log.write('\n# Nitrosamines' + '\n')
predict = clf.predict(data_test.loc[data_test['Nitro'] == 1, Fingerprint])
Log.write(metrics.classification_report(data_test.loc[data_test['Nitro'] == 1, 'Ames result'], predict, target_names=['Neg', 'Pos'], digits = 5) + '\n') 

print('\n\n---------Done--------')
Log.write('\n\n---------Done---------')
Log.close()




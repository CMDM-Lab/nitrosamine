# -*- coding: utf-8 -*-
"""
Created on Sun Sep 15 15:50:39 2024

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

Data = pd.DataFrame(Data.loc[Data['Nitro'] == 1])
Data = Data.reset_index()
Data = Data.drop(columns='index')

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
    clf.fit(train_X, train_Y)

    predict = clf.predict(train_X)    
    recall0_T = float(metrics.classification_report(train_Y, predict, digits = 5)[81:88])
    recall1_T = float(metrics.classification_report(train_Y, predict, digits = 5)[135:142])

    predict = clf.predict(test_X)    
    recall0 = float(metrics.classification_report(test_Y, predict, digits = 5)[81:88])
    recall1 = float(metrics.classification_report(test_Y, predict, digits = 5)[135:142])

    return recall0_T, recall1_T, recall0, recall1

def TT(fold):
    Re = np.zeros(6*50).reshape(6,50)
    j = -1
    print('----- ' + fold + ' start RF -----')
    for i in tqdm(range(1,101, 2)):
        j += 1
        Re[0, j] = i
        Re[1, j], Re[2, j], Re[3, j], Re[4, j] = RF(i)
        Re[5, j] = (Re[3, j] + Re[4, j])/2
    
    np.savetxt(fold + 'test.txt', Re)
    
    plt.figure(figsize=(21, 10))
    plt.plot(Re[0,:], Re[1,:],
             Re[0,:], Re[2,:],
             Re[0,:], Re[3,:],
             Re[0,:], Re[4,:],
             Re[0,:], Re[5,:],
             linewidth=5)
    plt.title(fold + 'Validation', fontsize=45)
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
train_X = data_f1.loc[:, Fingerprint]
train_Y = data_f1.loc[:, 'Ames result']
test_X = data_f2.loc[:, Fingerprint]
test_Y = data_f2.loc[:, 'Ames result']
TT(file + '_' + InputFP + '_Fold_1_')

train_X = data_f2.loc[:, Fingerprint]
train_Y = data_f2.loc[:, 'Ames result']
test_X = data_f1.loc[:, Fingerprint]
test_Y = data_f1.loc[:, 'Ames result']
TT(file + '_' + InputFP + '_Fold_2_')

print('Calculate best parameter')
F1_parameter = np.loadtxt(file + '_' + InputFP + '_Fold_1_test.txt')
F2_parameter = np.loadtxt(file + '_' + InputFP + '_Fold_2_test.txt')

F1_best_Score = max(F1_parameter[5,:])
F2_best_Score = max(F2_parameter[5,:])

F1_best_parameter = F1_parameter[0, np.where(F1_parameter[5,:]==F1_best_Score)[0] ].flatten()[0]
F2_best_parameter = F2_parameter[0, np.where(F2_parameter[5,:]==F2_best_Score)[0] ].flatten()[0]

Log.write('### Training result\n\n')
Log.write('Fold 1 best score: ' + str(F1_best_Score)  + '\n')
Log.write('Fold 1 best parameter: ' + str(int(F1_best_parameter))  + '\n')
Log.write('Fold 2 best score: ' + str(F2_best_Score) + '\n')
Log.write('Fold 2 best parameter: ' + str(int(F2_best_parameter))  + '\n')

Parameter = int(np.ceil( (F1_best_parameter + F2_best_parameter)/2 ) )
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


Log.write('### Final model' + '\n')

predict = clf.predict(train_X)  
Log.write('\n#Training' + '\n')  
Log.write(metrics.classification_report(train_Y, predict, target_names=['Neg', 'Pos'], digits = 5) + '\n')

predict = clf.predict(test_X)
Log.write('\n#Test' + '\n')    
Log.write(metrics.classification_report(test_Y, predict, target_names=['Neg', 'Pos'], digits = 5) + '\n')

Log.write('\n\n---------Done---------')
Log.close()

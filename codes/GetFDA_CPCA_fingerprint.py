# -*- coding: utf-8 -*-
"""
Created on Thu Feb  1 23:26:17 2024

@author: JR
"""

import pandas as pd
import numpy as np
from rdkit import Chem
from tqdm import tqdm

Data = pd.read_csv('Data.csv')

A,B=Data.shape
Data.insert(B, 'FDA_Category', np.ones(len(Data))*-1 )
Data.insert(B+1, 'FDA_Score', np.ones(len(Data))*-1 )

A,B=Data.shape
for i in range(22):
    Data.insert(B+i, 'FDA'+str(i), np.zeros(len(Data)) )

def FDARule(compound):
    FDA = np.zeros(22)
    
    patt = '[#8]=[#7]-[#7](-[#6H0])-[#6H0]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[0] = 1
    
    patt = '[#8]=[#7]-[#7](-[#6H0,#6H1])-[#6H0,#6H1]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[1] = 1
    
    patt = '[#8]=[#7]-[#7](-[#6])(-[#6])-[#6]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[2] = 1
    
    patt = '[#6H0]-[#7](-[#7]=[#8])-[#6H2]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[3] = 1
        
    patt = '[#6H0]-[#7](-[#7]=[#8])-[#6H3]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[4] = 1
        
    patt = '[#6H1]-[#7](-[#7]=[#8])-[#6H2]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[5] = 1
        
    patt = '[#6H1]-[#7](-[#7]=[#8])-[#6H3]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[6] = 1
        
    patt = '[#6H2]-[#7](-[#7]=[#8])-[#6H2]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[7] = 1
        
    patt = '[#6H2]-[#7](-[#7]=[#8])-[#6H3]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[8] = 1
    
    patt = '[#6](=[#8])(-[#8H1])'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[9] = 1
    
    patt = '[#6]1-[#6]-[#6]-[#6]-[#7]-1-[#7]=[#8]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[10] = 1
        
    patt = ['[#16]1~[*]~[*]~[*]~[*]~[#7]~1-[#7]=[#8]',
            '[*]1~[#16]~[*]~[*]~[*]~[#7]~1-[#7]=[#8]',
            '[*]1~[*]~[#16]~[*]~[*]~[#7]~1-[#7]=[#8]',
            '[*]1~[*]~[*]~[#16]~[*]~[#7]~1-[#7]=[#8]',
            '[*]1~[*]~[*]~[*]~[#16]~[#7]~1-[#7]=[#8]']
    
    for i in range(len(patt)):
        pat = Chem.MolFromSmarts(patt[i])
        if compound.HasSubstructMatch(pat) is True :
            FDA[11] = 1
        
    patt = '[*]1~[*]~[*]~[*]~[#7]~1-[#7]=[#8]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[12] = 1
    patt = '[*]1~[*]~[*]~[*]~[*]~[#7]~1-[#7]=[#8]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[12] = 1
        
    patt = '[#6]1-[#6]-[#8]-[#6]-[#6]-[#7]-1-[#7]=[#8]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[13] = 1
        FDA[12] = 0
        
    patt = '[*]1~[*]~[*]~[*]~[*]~[*]~[#7]~1-[#7]=[#8]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[14] = 1

    patt = '[*!#1]~[*!#1]~[*!#1]~[*!#1]~[*!#1]~[#7](-[#7]=[#8])~[*!#1]~[*!#1]~[*!#1]~[*!#1]~[*!#1]'
    patt = Chem.MolFromSmarts(patt)
    patt2 = '[#7R]-[#7]=[#8]'
    patt2 = Chem.MolFromSmarts(patt2)
    if compound.HasSubstructMatch(patt) is True and compound.HasSubstructMatch(patt2) is False:
        FDA[15] = 1
    
    patt = ['[#8]=[#7]-[#7](-[#6](~[F,Cl,Br,I]))',
            '[#8]=[#7]-[#7](-[#6]-[#6H1](=[#8]))',
            '[#8]=[#7]-[#7](-[#6]-[#6](=[#8])-[*!#6])',
            '[#8]=[#7]-[#7](-[#6]-[#6](=[#8])-[#8]-[*])',
            '[#8]=[#7]-[#7](-[#6]-[#6](=[#8])-[#17])',
            '[#8]=[#7]-[#7](-[#6]-[#6](~[#9])(~[#9])~[#9])',
            '[#8]=[#7]-[#7](-[#6]-[#6]#[#7])',
            '[#8]=[#7]-[#7](-[#6]-[#16](=[#8])=[#8])',
            '[#8]=[#7]-[#7](-[#6]-[#7+H3])',
            '[#8]=[#7]-[#7](-[#6]-[#7+](~[*])(~[*])(~[*]))',
            '[#8]=[#7]-[#7](-[#6]-[#7+](=[#8])(-[#8-]))'
            ]
    
    for i in range(len(patt)):
        pat = Chem.MolFromSmarts(patt[i])
        if compound.HasSubstructMatch(pat) is True :
            FDA[16] = 1
    
    patt2 = ['-[#6](~[F,Cl,Br,I])',
            '-[#6]-[#6H1](=[#8])',
            '-[#6]-[#6](=[#8])-[*!#6]',
            '-[#6]-[#6](=[#8])-[#8]-[*]',
            '-[#6]-[#6](=[#8])-[#17]',
            '-[#6]-[#6](~[#9])(~[#9])~[#9]',
            '-[#6]-[#6]#[#7]',
            '-[#6]-[#16](=[#8])=[#8]',
            '-[#6]-[#7+H3]',
            '-[#6]-[#7+](~[*])(~[*])(~[*])',
            '-[#6]-[#7+](=[#8])(-[#8-])'
            ]
    
    for i in range(len(patt)):
        for j in range(len(patt2)):
            pat = Chem.MolFromSmarts(patt[i]+patt2[j])
            if compound.HasSubstructMatch(pat) is True :
                FDA[17] = 1
    
    patt = 'a~[#6]-[#7](-[#7]=[#8])-[#6]~a'
    patt = Chem.MolFromSmarts(patt)
    if FDA[17] == 1:
        FDA[16] = 0

    patt = '[#8]=[#7]-[#7]~[#6]~[#6]-[#8H1]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[18] = 1
    
    patt = '[#8]=[#7]-[#7](~[#6]~[#6]-[#8H1])~[#6]~[#6]-[#8H1]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[19] = 1
        FDA[18] = 0

    patt = '[#8]=[#7]-[#7]-[#6]-a'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[20] = 1
        if FDA[16] == 1:
            FDA[16] = 0
     
    patt = '[#8]=[#7]-[#7]~[#6]~[#6]-[#6H3]'
    patt = Chem.MolFromSmarts(patt)
    if compound.HasSubstructMatch(patt) is True :
        FDA[21] = 1

    return FDA

print('FDA rule analyze')
list1 = []
for i in tqdm(range(len(Data) )):#len(Data)
    try:
        FDA = FDARule(Chem.MolFromSmiles(Data['SMILES'][i]))
        for j in range(len(FDA) ):
            Data.loc[i, 'FDA'+str(j)] = FDA[j]
    except:
        list1.append(i)

def FDAScoe(n):
    #Base
    if n['FDA3'] == 1 or n['FDA5'] == 1 or n['FDA6'] == 1:
        S = 3
    elif n['FDA4'] == 1:
        S = 2
    elif n['FDA7'] == 1 or n['FDA8'] == 1:
        S = 1
    else:
        S = 0
    #Add
    AddScroe = [3, 3, 3, 2, 1, 1, 1, 
                1, 2, 1, 2, -1, -1]
    for FDA in range(9, 22):
        if n['FDA' + str(FDA)] == 1:
            S = S + AddScroe[FDA - 9]
    return S

def FDACetagory(n):
    if n['FDA0'] == 1 or n['FDA1'] == 1 or n['FDA2'] == 1:
        C = 1500
    elif n['FDA0'] != 1 and n['FDA1'] != 1 and n['FDA2'] != 1:
        if n['FDA_Score'] >= 4:
            C = 1500
        elif n['FDA_Score'] == 3:
            C = 400
        elif n['FDA_Score'] == 2:
            C = 100
        elif n['FDA_Score'] <= 1:
            C = 18
    return C


print('Calculating FDA Score')
for i in tqdm(range(len(Data) )):
    if Data.loc[i, 'Nitro'] == 1:
        Data.loc[i, 'FDA_Score'] = FDAScoe(Data.loc[i, :])

print('\nCalculating FDA Cetagory')
for i in tqdm(range(len(Data) )):
    if Data.loc[i, 'Nitro'] == 1:
        Data.loc[i, 'FDA_Category'] = FDACetagory(Data.loc[i, :])

Data = Data.set_index('CID')
Data.to_csv('Data_FDA_V5.csv')

print('\n\n---------Done--------')







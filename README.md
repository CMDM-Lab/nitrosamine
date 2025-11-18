# Nitrosamine
This is the repository of datasets and codes of the jounal paper titled "Integrating Explainable Artificial Intelligence and Carcinogenic Potency Characterization for Safer Nitrosamine Risk Assessment in Drug Synthesis."

This project is licensed under the terms of the MIT license.

## Requirements
The scripts were run using Python 3 in miniconda environment. The following packages are required in this project.

joblib                       1.5.1
matplotlib-base              3.10.5
numpy                        1.26.4
pandas                       2.3.1
rdkit                        2022.09.3
scikit-learn                 1.7.1
tqdm                         4.67.1

All the scripts and their input files should be put in the same folder to work as expected.

## Data Augmentation
The three scripts, including "Oversampling.py", "PsuedoData.py", and "PsuedoData+matebolic.py" are utilized to increase Ames-negative nitrosamines to balance data. The steps to implement the 5 strategies in the paper to synthesize data are introduced below.

### Oversampling

### Metabolite addition

### Metabolites + Oversampling

### Analog addition

### Metabolites + Analogs

## Model construction
"RF_Allkind.py", "RF_NitroOnly.py"

## Explainability via LIME
"Analyze_LIME.py"

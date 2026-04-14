# World Bank Loan Risk Analysis



## Problem

Can we predict whether a country will repay its debt?



This project analyzes World Bank (IBRD) loan data to identify countries at risk of delayed repayment.



---



## Dataset

World Bank - IBRD Statement of Loans and Guarantees



---



## Methods

- Data cleaning and preprocessing
- Feature engineering (Loan Age, Time Ratio, Repayment Gap)
- Principal Component Analysis (PCA)
- Clustering (K-Means)
- Supervised learning:
  - Decision Tree
  - Random Forest
  - KNN

## Results

- AUC ≈ 0.87
- Random Forest performs best
- Key predictive variables:
  - Average Loan Age
  - Disbursed Amount
  - Number of Loans


\---



## Key Insight



Simple macro-level features already provide strong predictive power for credit risk.



---



## Tech Stack



- Python

- pandas / numpy

- scikit-learn

- matplotlib / seaborn





---

## Visualizations

![Clusters](Images/Cluester%20des%20pays.png)
![ROC Curve](Images/Courbe%20roc.png)
![Top borrowers](Images/top10%20pays%20emprunteurs.png)

\## How to run



```bash

pip install -r requirements.txt

python analysis.py


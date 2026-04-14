\# World Bank Loan Risk Analysis



\## Problem

Can we predict whether a country will repay its debt?



This project analyzes World Bank (IBRD) loan data to identify countries at risk of delayed repayment.



\---



\## Dataset

World Bank - IBRD Statement of Loans and Guarantees



\---



\## Methods



\- Data cleaning and preprocessing

\- Feature engineering (Loan Age, Time Ratio, Repayment Gap)

\- Principal Component Analysis (PCA)

\- Clustering (K-Means)

\- Supervised learning:

&#x20; - Decision Tree

&#x20; - Random Forest

&#x20; - KNN



\---



\## Results



\- AUC ≈ 0.87

\- Random Forest performs best

\- Key predictive variables:

&#x20; - Average Loan Age

&#x20; - Disbursed Amount

&#x20; - Number of Loans



\---



\## Key Insight



Simple macro-level features already provide strong predictive power for credit risk.



\---



\## Tech Stack



\- Python

\- pandas / numpy

\- scikit-learn

\- matplotlib / seaborn





\---

## Visualizations

![Clusters](images/Cluester des pays.png)
![ROC Curve](images/Courbe roc.png)
![Top borrowers](images/top10 pays emprunteurs.png)

\## How to run



```bash

pip install -r requirements.txt

python analysis.py


# Understanding Online Discourse: A Full-Spectrum Machine Learning Study on Social Media Text Data

## 🎯 Objective
To design and implement a comprehensive, end-to-end machine learning pipeline on a social media / text dataset that demonstrates theoretical understanding and practical implementation of the complete ML syllabus — spanning regression, classification, probabilistic modeling, and unsupervised clustering — using a single cohesive dataset and narrative thread.

## 📋 Problem Statement
Social media platforms generate millions of text interactions daily. Hidden within this data are patterns of user behavior, content engagement, spam, sentiment, and community structure. This project acts as a unified **social media analytics intelligence system** by answering the following business questions:

| # | Research Question | Algorithm(s) Covered | Notebook |
|---|---|---|---|
| 1 | Can we predict a post's **engagement score** from a single metadata trait? | Simple Linear Regression | `01_SLR_Engagement.ipynb` |
| 2 | Can we predict engagement from multiple factors combined? | Multiple Linear Regression | `02_MLR_Engagement.ipynb` |
| 3 | Can we predict whether a user will **churn / go inactive**? | Logistic Regression | `03_LogisticRegression_Churn.ipynb` |
| 4 | Can we automatically classify **spam vs. ham messages**? | Naïve Bayes (Multinomial + Bernoulli) | `04_NaiveBayes_SpamHam.ipynb` |
| 5 | Can we discover **natural communities/topics** among users/posts? | K-Means, Hierarchical, DBSCAN + PCA | `05_Clustering_UserSegments.ipynb` |

## 📦 Data Sources
- **Telecom Churn Dataset (`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`)**: Predicts user cancellation/churn modeling. (Used for Module 3)
- **Twitter User Metadata (`data/gender-classifier-DFE-791531.csv`)**: Used to extract numeric metrics (favorites, tweet counts, text length) for engagement prediction, scaling, filtering, and segment clustering. (Used for Module 1, 2, and 5)
- **SMS Spam Collection (`data/SMSSpamCollection`)**: Used for text processing and Naïve Bayes text classification. (Used for Module 4)
- **Reddit & Twitter Raw Data**: Alternate textual data (Included for completeness but lacked numerical interaction values for primary regressions).

## 🚀 Unified Narrative Thread
*"You are a data scientist at a social media analytics firm. Your job is to build a complete intelligence system: predict what content performs well, flag who might leave the platform, filter spam automatically, and segment your user base into meaningful groups — all from the same platform data."*

## 📁 Repository Structure
```
project/
│
├── data/                        # Datasets (CSV/TSV)
├── notebooks/
│   ├── 01_SLR_Engagement.ipynb
│   ├── 02_MLR_Engagement.ipynb
│   ├── 03_LogisticRegression_Churn.ipynb
│   ├── 04_NaiveBayes_SpamHam.ipynb
│   └── 05_Clustering_UserSegments.ipynb
├── report/
│   └── final_report.md            # The theoretical breakdown and interpretation (Exportable to PDF via IDE)
└── README.md
```

## ✅ Usage
Run the python notebooks via Jupyter, VS Code, or Google Colab sequentially. Ensure you have installed standard data science packages (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`, `statsmodels`).

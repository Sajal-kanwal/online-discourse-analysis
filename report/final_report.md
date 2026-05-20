# Final Report: Understanding Online Discourse
**A Full-Spectrum Machine Learning Study on Social Media Text Data**

## 1. Executive Summary
This project acts as an end-to-end intelligence system for a social media analytics firm. By evaluating five distinct modules spanning supervised continuous prediction (Linear Regression), discrete classification (Logistic Regression, Naïve Bayes), and unsupervised structure discovery (Clustering), we modeled the lifecycle and mechanics of user engagement. 

Using datasets like `gender-classifier-DFE-791531.csv` and `WA_Fn-UseC_-Telco-Customer-Churn.csv`, we can successfully profile users, predict when they might abandon a platform, remove noisy spam text interactions, and organize large metadata samples into actionable marketing segments.

---

## 2. Technical Findings & Methodology

### Module 1 & 2: Predicting Engagement (SLR & MLR)
- **Objective:** Determine if content engagement metrics (like `retweet_count`) can be estimated using profile characteristics (like the number of favorites or tweet metadata length).
- **Methods Used:** OLS Regression, Residual Homoscedasticity Checks, Variance Inflation Factor (VIF), and Recursive Feature Elimination (RFE).
- **Theoretical Takeaways:** 
  - **SLR:** The simple linear relationship proved weak on its own when mapping purely favorites to retweets, illustrating that social media vitality is a highly multi-dimensional problem. Plotting residuals demonstrated significant variance.
  - **MLR:** Introducing more features (text length, tweet density, dummy-coded user groupings) improved adjusted R². The VIF check effectively identified features carrying repetitive variance.

### Module 3: Churn Prediction (Logistic Regression)
- **Objective:** Predict if a user active on a service will "churn" (become inactive) based on behavioral trends and account longevity.
- **Methods Used:** Maximum Likelihood Estimation (MLE), Confusion Matrix derivation, ROC & AUC Curve mapping.
- **Theoretical Takeaways:**
  - Standard scaling combined with binary classification gave explicit probabilities (log-odds) for user dropout. 
  - The ROC curve allowed us to visualize the sensitivity (True Positive Rate) against the fallout (False Positive Rate). A high AUC score verified that Logistic Regression is exceptionally capable of modeling binary state transitions (active vs. inactive).

### Module 4: Intelligent Filtration (Naïve Bayes)
- **Objective:** Ensure platform integrity by automatically sorting text inputs into Spam or Ham.
- **Methods Used:** Multinomial Naïve Bayes vs. Bernoulli Naïve Bayes, TF-IDF vs. Count Vectorization, Laplace Smoothing.
- **Theoretical Takeaways:**
  - Multinomial NB performed optimally for word frequency-based mapping. By leveraging Bayes\' theorem—extrapolating the probability of a text being "Spam" given its textual predictors—the model effectively mapped explicit stopword-filtered matrices into precise filtering pipelines. 
  - We analyzed the theoretical importance of Laplace smoothing to prevent models from mathematically breaking upon encountering undiscovered terms (probability of 0).

### Module 5: User Segmentation (Unsupervised Clustering)
- **Objective:** Automatically classify the platform's user base into distinct personas without an existing label target.
- **Methods Used:** PCA dimensionality reduction, K-Means (Elbow method + Silhouette Score), Agglomerative Hierarchical Clustering (Dendrograms), and DBSCAN.
- **Theoretical Takeaways:**
  - **PCA:** Allowed the multidimensional engagement tracking features to be reduced to a 2D plane for clean spatial analysis representing >90% of variance.
  - **K-Means / Hierarchical:** We successfully discovered primary structural groupings (clusters) that indicate different "archetypes" of platform engagers (e.g. passive scrollers, heavy engagers).
  - **DBSCAN:** Extremely useful for treating anomalous users (bot accounts, isolated users) as noise rather than severely distorting the standard centroid clusters.

---

## 3. Forward Outlook (AutoML & GenAI Integration)
Through the baseline built from these classical Machine Learning implementations, this exact framework scales organically to modern Data Science platforms. We envision expanding these findings with **AutoML frameworks (PyCaret / TPOT)** to instantaneously trial 30+ models automatically comparing Gradient Boosting against our Logistic findings.

Furthermore, leveraging **Generative AI** inside Module 5's Clustering outputs enables us to pass the centroids directly into an LLM and mathematically generate fully automated semantic "Marketing Persona Definitions" without human labeling.

---
*Note: To print this document as a PDF, please use your IDE's "Markdown to PDF" export tooling or print from a web browser.*

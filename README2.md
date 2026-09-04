# 🍳 Scikit-Learn Cookbook

Welcome to the **Scikit-Learn Cookbook**! This repository is a step-by-step, hands-on educational guide designed to help beginners and intermediate practitioners master machine learning concepts using **scikit-learn**.

Instead of theoretical hand-waving, this cookbook offers highly documented, runnable Python scripts exploring the core estimator API, data preprocessing pipelines, classical supervised models, validation methodologies, ensemble architectures, and unsupervised clustering.

---

## ⚡ Setup & Quickstart

This project manages its dependencies safely and efficiently using [**uv**](https://github.com/astral-sh/uv), a fast Python package installer and resolver.

### 1. Prerequisites
Make sure you have `uv` installed. If you don't, install it via:
```bash
# macOS/Linux
curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh
```

### 2. Synchronization & Installation
Clone the repository, navigate to the folder, and synchronize the virtual environment:
```bash
# Install and sync all dependencies listed in pyproject.toml / uv.lock
uv sync
```

### 3. Run Any Script
Execute any script within the isolated environment using:
```bash
uv run <script_name>.py

# Example: Run the estimator philosophy script
uv run 01d_estimator_api_philosophy.py
```

---

## 🗺️ Categorized Table of Contents & Learning Path

The cookbook is organized into 11 logical, progressive modules. Each script is self-contained, heavily commented, and mapped to diagnostic visualizations inside the `notes/` directory.

### 📦 01. Estimator API Basics & Philosophy
Understand the core foundation of scikit-learn s architectural design: Transformers vs. Predictors.
* **`01a_iris_sample.py`**: Introduces Iris dataset exploration, target mapping, class distribution, and clean integration using Pandas `as_frame=True`.
* **`01b_estimator_api_rawfeatures.py`**: Demonstrates training a basic estimator directly on raw features to understand standard output parameters.
* **`01c_scaling_vs_raw_features.py`**: Compares model performance and learned coefficient scales with and without feature scaling (`StandardScaler`).
* **`01d_estimator_api_philosophy.py`**: Deeply explains the three pillars of the Scikit-Learn API: `.fit()`, `.transform()`, and `.predict()`, and highlights how to prevent training-to-test **data leakage**.

### 🛠️ 02. Data Preprocessing & Scaling
Discover how to scale numeric measurements so that features with larger ranges do not disproportionately bias models.
* **`02a_make_classification_sample.py`**: Generates synthetic classification datasets using `make_classification`.
* **`02b_data_splitting_stratification.py`**: Explores the mechanics of splitting datasets and the absolute necessity of class stratification (`stratify=y`) in classification.
* **`03a_load_wine_sample.py`**: Explores the Wine dataset, focusing on multi-class properties.
* **`03b_feature_scaling_normalization.py`**: Exhaustive guide detailing `StandardScaler`, `MinMaxScaler`, and `RobustScaler`, demonstrating when and why to use each depending on data skewness and outliers.

<img src="notes/Scalers_Comparison.jpeg" alt="Scalers Comparison" width="700">

### 🏷️ 03. Categorical Feature Encoding
Learn to cleanly transform text and categorical features into a format suitable for mathematical models.
* **`04a_ordinalencoder.py`**: Applies `OrdinalEncoder` for naturally ordered variables (e.g., Low $\rightarrow$ Medium $\rightarrow$ High).
* **`04b_onehotencoder.py`**: Applies `OneHotEncoder` for nominal variables, handling unseen categories gracefully and avoiding the dummy variable trap.
* **`04c_categorical_feature_encoding.py`**: Multi-strategy comparison showing how to choose the right encoder for varying categorical features.

### 🩹 04. Missing Data Imputation
Handle real-world messy datasets where some columns or entries are missing.
* **`05a_load_diabetes.py`**: Explores the Diabetes dataset for regression tasks.
* **`05b_missingvalue.py`**: Explores how missing values are represented (`NaN`, sentinel markers) and why they break models.
* **`05c_simpleimputer.py`**: Demonstrates univariate imputation using mean, median, mode, or constant strategies.
* **`05d_knnimputer.py`**: Implements multivariate nearest-neighbor imputation (`KNNImputer`) which replaces missing entries based on row similarity.
* **`05e_missing_data_imputation.py`**: A side-by-side performance and distribution comparison of simple vs. KNN-based imputation.

### 🧬 05. Columns, Transformers & Pipelines
Combine preprocessing steps and model fitting into a single, cohesive, leak-proof workflow.
* **`06a_columntransformer.py`**: Demonstrates selective preprocessing (e.g., scaling numerical columns while one-hot encoding categorical ones) using `ColumnTransformer`.
* **`06b_columntransformer_pipeline.py`**: Pairs selective preprocessing and estimator fitting into a single end-to-end `Pipeline`.
* **`07a_breast_cancer.py`**: Inspects and prepares the Breast Cancer Wisconsin dataset for binary classification.
* **`07b_cross_val_score.py`**: Performs robust $K$-Fold cross-validation using `cross_val_score`.
* **`07c_scikit_learn_pipeline.py`**: Demonstrates building, fitting, and validating an end-to-end ML Pipeline without training-to-test leakage.

<img src="notes/cross_val_score.jpeg" alt="Cross Validation Score" width="700">

### 📈 06. Supervised Learning: Regression
Study predictive modeling on continuous target variables.
* **`08a_score_error.py`**: Clarifies the difference between evaluation metrics (e.g., $R^2$, Mean Squared Error, Mean Absolute Error).
* **`08b_linear_regression.py`**: Implements Ordinary Least Squares (OLS) regression, interpreting slopes, intercepts, and residuals.
* **`09a_linear_regularization_models_comparison.py`**: Comprehensive visual comparison of Lasso, Ridge, and ElasticNet penalties.
* **`09b_linear_regularization_models_comparison.py`**: Focuses on tuning regularization strength ($\alpha$) to prevent overfitting.
* **`09c_regularized_regression_ridge_lasso.py`**: Explains $L_1$ (Lasso, feature selection) and $L_2$ (Ridge, weight shrinkage) mathematical behaviors.

<img src="notes/LinearRegression.jpeg" alt="Linear Regression" width="700">

### 📊 07. Supervised Learning: Classification
Predict categorical labels and class probabilities using linear and non-linear boundaries.
* **`10a_logistic_regression.py`**: Explores Logistic Regression, logits, probability outputs, and classification decision boundaries.
* **`10b_logistic_regression.py`**: Extends Logistic Regression to multinomial multiclass environments.

<img src="notes/LogisticRegression.jpeg" alt="Logistic Regression" width="700">
<img src="notes/Linear-vs-Logistic.jpeg" alt="Linear vs Logistic Regression" width="700">

* **`11a_make_circles.py`**: Generates concentric, non-linearly separable circle datasets to test non-linear kernels.
* **`11b_support_vector_machines.py`**: Explores Support Vector Machines (SVM), explaining margins, support vectors, and linear vs. Radial Basis Function (RBF) kernels.

<img src="notes/SVM.jpeg" alt="SVM Concepts" width="700">
<img src="notes/SVCRBF-LieanrSVC.jpeg" alt="SVC RBF vs Linear SVC" width="700">

* **`12a_countvectorizer.py`**: Converts raw text strings into token-frequency feature vectors.
* **`12b_multinomial_nb.py`**: Implements Multinomial Naive Bayes for text classification.
* **`12c_gaussian_nb.py`**: Implements Gaussian Naive Bayes for continuous numeric features.
* **`12d_naive_bayes_classification.py`**: Compares Naive Bayes variants and explains conditional probability assumptions.
* **`13_k_nearest_neighbors.py`**: Implements K-Nearest Neighbors (KNN), exploring the bias-variance trade-off by varying the neighbor parameter $K$.

<img src="notes/KNearestNeighbors.jpeg" alt="K-Nearest Neighbors" width="700">

* **`14_decision_trees.py`**: Builds decision trees, explaining node splits based on Gini/Entropy, max depth boundaries, and feature importance.

<img src="notes/DecisionTree.jpeg" alt="Decision Tree Structures" width="700">

### 🎯 08. Model Evaluation & Hyperparameter Tuning
Learn how to rigorously evaluate classification performance and systematically search for optimal model hyperparameters.
* **`15_model_evaluation_metrics.py`**: Details the multi-class and binary metrics including Accuracy, Precision, Recall, F1-Score, ROC-AUC, and the Confusion Matrix.
* **`16_cross_validation_resampling.py`**: Compares K-Fold, Stratified K-Fold, and Resampling techniques.
* **`17_hyperparameter_tuning.py`**: Contrasts exhaustive `GridSearchCV` vs. stochastic `RandomizedSearchCV` in efficiency, accuracy, and computational budget.

<img src="notes/GridSearchCV_RandomizedSearchCV.jpeg" alt="GridSearchCV vs RandomizedSearchCV" width="700">
<img src="notes/Grid-vs-Random.jpeg" alt="Grid vs Random Search Grid" width="700">

### 🌳 09. Ensemble Architectures & Boosting
Combine multiple weak predictors to construct powerful robust ensembles.
* **`18_random_forest.py`**: Explores bootstrap aggregating (Bagging) using Random Forests, evaluating feature importances and Out-of-Bag (OOB) error.

<img src="notes/RandomForest.jpeg" alt="Random Forest Mechanics" width="700">

* **`19_adaboost_ensembles.py`**: Demonstrates adaptive boosting (AdaBoost) sequentially training shallow stumps to focus on misclassified samples.
* **`20_gradient_boosting.py`**: Compares classic Gradient Boosting Machines (GBM) with the ultra-fast Histogram-Based Gradient Boosting (`HistGradientBoostingClassifier`), showcasing how they handle splitting on large datasets.

<img src="notes/GradientBoosting-HistGB.jpeg" alt="Gradient Boosting & HistGB" width="700">

* **`21_permutation_feature_importance.py`**: Explains model-agnostic feature importance using column shuffle/permutation evaluation.

### 🌌 10. Unsupervised Learning & Clustering
Group data points, perform dimensionality reduction, and extract underlying structure from unlabeled data.
* **`22_pca_dimensionality_reduction.py`**: Applies Principal Component Analysis (PCA) to reduce high-dimensional spaces to lower-dimensional representations while preserving variance.

<img src="notes/PCA.jpeg" alt="PCA Projection" width="700">

* **`23_kmeans_clustering.py`**: Implements K-Means clustering, utilizing the Elbow method and Silhouette scores to determine optimal cluster counts.

<img src="notes/K-Means.jpeg" alt="K-Means Clustering" width="700">

* **`24_dbscan_clustering.py`**: Uses density-based clustering (DBSCAN) to discover clusters of arbitrary shapes and automatically flag noise points.
* **`25_hierarchical_clustering.py`** & **`create_dendrogram.py`**: Demonstrates Agglomerative Hierarchical Clustering, drawing tree-like hierarchical relationships.

<img src="notes/Dendrogram.png" alt="Hierarchical Dendrogram" width="700">

### 🚨 11. Anomaly Detection
Identify rare items, events, or observations that raise suspicions by differing significantly from the majority of the data.
* **`26_anomaly_detection_isolation_forest.py`**: Pits tree-based anomaly isolation (`IsolationForest`) against density-based local outlier calculation (`LocalOutlierFactor`).

| Algorithm | Method | Best For | Diagram |
| :--- | :--- | :--- | :--- |
| **Isolation Forest** | Isolates anomalies by randomly partitioning features. | High-dimensional data, global anomalies. | <img src="notes/IsolationForest.jpeg" alt="Isolation Forest" width="350"> |
| **Local Outlier Factor** | Measures local density deviation compared to neighbors. | Local anomalies, clustered outliers. | <img src="notes/LocalOutlierFactor.jpeg" alt="Local Outlier Factor" width="350"> |

---

## 🔬 Learning Methodology & Best Practices

1. **Avoid Data Leakage**: Always split your data *before* fitting transformers (e.g., `StandardScaler`, `SimpleImputer`). Apply `fit` only on training data, and use `transform` on both training and test sets. Better yet, wrap everything inside a `Pipeline`.
2. **Stratified Splitting**: For classification, use `stratify=y` inside `train_test_split` to ensure training and test sets maintain identical class distributions.
3. **Cross-Validation**: Never trust a single train/test split. Use $K$-Fold cross-validation to get a stable, generalizable performance estimate.
4. **Regularization**: Add $L_1$ or $L_2$ penalties to your linear models when features are highly correlated or when training data is limited to prevent severe overfitting.
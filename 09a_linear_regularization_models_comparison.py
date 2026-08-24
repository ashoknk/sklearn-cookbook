"""
===============================================================================
Scikit-Learn - Quickstart Comparison of Linear & Regularized Regression Models
===============================================================================
This script provides a compact implementation comparing standard Linear 
Regression with regularized variants (Ridge, Lasso, ElasticNet) and their 
cross-validated auto-tuning counterparts (RidgeCV, LassoCV, ElasticNetCV).

Workflow:
1. Generate synthetic regression data (make_regression).
2. Train-test split.
3. Fit baseline OLS, fixed-alpha, and auto-tuned CV models.
4. Evaluate performance via test set R² scores.
===============================================================================
"""

import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import (
    ElasticNet,
    ElasticNetCV,
    Lasso,
    LassoCV,
    LinearRegression,
    Ridge,
    RidgeCV,
)
from sklearn.model_selection import train_test_split

# 1. Generate a simple regression dataset
X, y = make_regression(
    n_samples=100, n_features=10, n_informative=5, noise=1.0, random_state=42
)

# 2. Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Fit standard models
ols = LinearRegression().fit(X_train, y_train)
ridge = Ridge(alpha=1.0).fit(X_train, y_train)
lasso = Lasso(alpha=0.1).fit(X_train, y_train)
elastic = ElasticNet(alpha=0.1, l1_ratio=0.5).fit(X_train, y_train)

# 4. Fit cross-validated models (automatically tunes alpha)
ridge_cv = RidgeCV().fit(X_train, y_train)
lasso_cv = LassoCV().fit(X_train, y_train)
elastic_cv = ElasticNetCV().fit(X_train, y_train)

# 5. Evaluate R² scores on the test set
print(f"OLS Score         : {ols.score(X_test, y_test):.4f}")
print(f"Ridge CV Score    : {ridge_cv.score(X_test, y_test):.4f}")
print(f"Lasso CV Score    : {lasso_cv.score(X_test, y_test):.4f}")
print(f"ElasticNet CV Score: {elastic_cv.score(X_test, y_test):.4f}")
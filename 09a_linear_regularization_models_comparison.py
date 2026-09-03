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

1. LinearRegression (Ordinary Least Squares - OLS):
   - What it does: The standard, basic linear regression algorithm.
   - Unique Capability: It tries to fit the training data completely without 
     applying any penalties or restrictions. 
   - Best for: Clean datasets with simple relationships where overfitting is 
     not a concern.

2. Ridge:
   - What it does: Adds L2 regularization (penalty on large weights) to prevent 
     overfitting.
   - Unique Capability: Shrinks feature coefficients close to zero without 
     dropping any features completely. Unlike Lasso, it keeps all features 
     active, making it great when almost every feature contributes slightly to 
     the outcome.

3. Lasso:
   - What it does: Adds L1 regularization (penalty on absolute weight values) 
     to prevent overfitting.
   - Unique Capability: Performs automatic feature selection by driving useless 
     feature coefficients to EXACTLY zero. Unlike Ridge, it can completely eliminate 
     irrelevant variables.

4. ElasticNet:
   - What it does: Combines both Ridge (L2) and Lasso (L1) penalties into a single 
     model.
   - Unique Capability: Balances feature elimination and weight shrinkage. It handles 
     correlated features better than Lasso alone (which might pick one correlated 
     feature randomly and drop the rest).

5. RidgeCV, LassoCV, ElasticNetCV (Auto-Tuning Variants):
   - What they do: Perform the exact same regression as their base counterparts, 
     but automatically tune the regularization parameter (alpha) using 
     built-in cross-validation.
   - Unique Capability: Eliminates guesswork! Instead of manually picking a random 
     alpha value (like alpha=0.1 or 1.0), these CV classes test multiple 
     alpha values automatically during training to pick the best performer.

===============================================================================
L1 Regularization (Lasso)
    How it works: It adds a penalty equal to the absolute value of the weights.
    Key Characteristic: It can force feature weights down to exactly zero.

L2 Regularization (Ridge)
    How it works: It adds a penalty equal to the squared value of the weights.
    Key Characteristic: It shrinks weights close to zero, but almost never sets them to exactly zero.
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

# 3. Fit standard models (Manual alpha guessing)
ols = LinearRegression().fit(X_train, y_train)
ridge = Ridge(alpha=1.0).fit(X_train, y_train)
lasso = Lasso(alpha=0.1).fit(X_train, y_train)
elastic = ElasticNet(alpha=0.1, l1_ratio=0.5).fit(X_train, y_train)

# 4. Fit cross-validated models (automatically tunes alpha)
ridge_cv = RidgeCV().fit(X_train, y_train)
lasso_cv = LassoCV().fit(X_train, y_train)
elastic_cv = ElasticNetCV().fit(X_train, y_train)

# To evaluate standard LinearRegression using cross-validation to measure its performance across data folds, 
# use cross_val_score(LinearRegression(), X, y) function instead

# 5. Evaluate R² scores on the test set
print(f"OLS Score         : {ols.score(X_test, y_test):.4f}")
print(f"Ridge CV Score    : {ridge_cv.score(X_test, y_test):.4f}")
print(f"Lasso CV Score    : {lasso_cv.score(X_test, y_test):.4f}")
print(f"ElasticNet CV Score: {elastic_cv.score(X_test, y_test):.4f}")
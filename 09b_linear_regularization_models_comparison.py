"""
===============================================================================
Scikit-Learn - Quickstart Comparison of Linear & Regularized Regression Models
===============================================================================
This script provides a compact implementation comparing standard Linear 
Regression with regularized variants (Ridge, Lasso, ElasticNet) and their 
cross-validated auto-tuning counterparts (RidgeCV, LassoCV, ElasticNetCV).

Workflow:
1. Generate synthetic regression data (make_regression).
2. Train-test split & feature scaling.
3. Fit baseline OLS, fixed-alpha, and auto-tuned CV models.
4. Evaluate performance via Train RMSE, Test RMSE, and Test R² scores.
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
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Generate a simple regression dataset
X, y = make_regression(
    n_samples=100, n_features=10, n_informative=5, noise=1.0, random_state=42
)

# 2. Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling (best practice when applying regularization penalties)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Fit standard models
ols = LinearRegression().fit(X_train_scaled, y_train)
ridge = Ridge(alpha=1.0).fit(X_train_scaled, y_train)
lasso = Lasso(alpha=0.1).fit(X_train_scaled, y_train)
elastic = ElasticNet(alpha=0.1, l1_ratio=0.5).fit(X_train_scaled, y_train)

# 4. Fit cross-validated models (automatically tunes alpha)
ridge_cv = RidgeCV().fit(X_train_scaled, y_train)
lasso_cv = LassoCV().fit(X_train_scaled, y_train)
elastic_cv = ElasticNetCV().fit(X_train_scaled, y_train)

# Dictionary to easily iterate through all models
models = {
    "Linear Regression (OLS)": ols,
    "Ridge (alpha=1.0)": ridge,
    "Lasso (alpha=0.1)": lasso,
    "ElasticNet (alpha=0.1, l1_ratio=0.5)": elastic,
    "RidgeCV": ridge_cv,
    "LassoCV": lasso_cv,
    "ElasticNetCV": elastic_cv,
}

# 5. Calculate and display RMSE and R² metrics
print("=" * 60)
print(f"{'Model':<38} | {'Train RMSE':<10} | {'Test RMSE':<10} | {'Test R²':<8}")
print("=" * 60)

for name, model in models.items():
    train_rmse = np.sqrt(mean_squared_error(y_train, model.predict(X_train_scaled)))
    test_rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test_scaled)))
    r2 = r2_score(y_test, model.predict(X_test_scaled))
    
    print(f"{name:<38} | {train_rmse:<10.4f} | {test_rmse:<10.4f} | {r2:<8.4f}")

print("=" * 60)
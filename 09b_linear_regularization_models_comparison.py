"""
===============================================================================
Scikit-Learn - Quickstart Comparison of Linear & Regularized Regression Models
===============================================================================
How to diagnose overfitting by comparing Train RMSE vs. Test RMSE, alongside proper feature scaling.  
Is the model  actually generalizing or memorizing data?

A model that gets a low Train RMSE but a high Test RMSE is memorizing the data (overfitting). 
Comparing both metrics tells you if your penalty (alpha) is actually doing its job.  

Regularized models (Ridge, Lasso, ElasticNet) rely heavily on hyperparameter tuning (alpha) to prevent overfitting, 
and built-in Cross-Validation (-CV) classes automate that optimization cleanly.  
Standard LinearRegression can easily overfit or fail when features are noisy or correlated.
Regularized models solve this by adding penalties, but manually guessing alpha values (0.1 or 1.0) is inefficient and risky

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
# Regularization penalties (alpha) punish large weights. If features are on different scales, 
# Regularization unfairly penalizes features with larger numerical ranges rather than useless ones.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Fit standard models (Manual alpha guessing)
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


"""R^2 (Relative Score) = The Test Grade:
It measures how well your model captured the overall pattern on a scale from 0 to 1 (or 0% to 100%).Real-world example: 
An R^2 score of 0.95 (95%) means your model successfully explains 95% of why house prices go up 
or down based on features like square footage, bedrooms, and location.


RMSE (Real-World Units) = The Ruler
What it means: Root Mean Squared Error (RMSE) measures the actual size of your average mistake in the exact same units as 
your target variable (dollars, degrees, pounds, or test points).
"""

"""
===============================================================================
MODEL PERFORMANCE METRICS BREAKDOWN & INTERPRETATION
===============================================================================

1. Linear Regression (OLS)
   - Train RMSE: 0.9511 | Test RMSE: 1.1243 | Test R²: 0.9999
   - Takeaway: Performs exceptionally well, explaining 99.99% of patterns. 
     Because Train and Test RMSE are very close, there is no overfitting.

2. Ridge (alpha=1.0)
   - Train RMSE: 1.5092 | Test RMSE: 2.3851 | Test R²: 0.9997
   - Takeaway: The L2 penalty slightly increased test error (1.12 -> 2.38). 
     An alpha of 1.0 was too aggressive for this clean data, causing minor 
     underfitting.

3. ElasticNet (alpha=0.1, l1_ratio=0.5)
   - Train RMSE: 4.6265 | Test RMSE: 7.4806 | Test R²: 0.9966
   - Takeaway: Combining L1 and L2 penalties with alpha=0.1 was far too strong, 
     causing test error to jump to 7.48. Auto-tuning (ElasticNetCV) 
     prevents picking these overly harsh manual settings.

SUMMARY TAKEAWAY:
Comparing Train vs. Test RMSE reveals if a penalty is helpful or too strong. 
If Test RMSE degrades significantly, your alpha parameter is set too high.
"""
"""
===============================================================================
Core Mathematical Regression Models: OLS & Evaluation Metrics
===============================================================================
Workflow:
  Load Data  -->  Train/Test Split  -->  Fit OLS Model  -->  Predict Target
  load_diabetes   train_test_split       LinearRegression     predict()

Key Metrics:
- MAE (Mean Absolute Error) : Average absolute error magnitude.
- MSE (Mean Squared Error)   : Penalizes larger errors more heavily.
- R² (Coefficient of Det.)  : Proportion of variance explained (1.0 is best).
===============================================================================
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Sample ground truth and predicted values
y_true = np.array([3.0, -0.5, 2.0, 7.0])
y_pred = np.array([2.5, 0.0, 2.0, 8.0])

# 2. Calculate regression metrics using Scikit-Learn
mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)

# 3. Display the results
print(f"MAE: {mae:.4f}")  # Output: 0.5000
print(f"MSE: {mse:.4f}")  # Output: 0.3750
print(f"R2 : {r2:.4f}")  # Output: 0.9486
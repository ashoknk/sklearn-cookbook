"""
===============================================================================
Core Mathematical Regression Models: OLS & Evaluation Metrics
===============================================================================
Workflow:
  Load Data  -->   Train/Test Split  -->  Fit OLS Model  -->  Predict Target. --> Metrics 
  load_diabetes()  train_test_split()     LinearRegression()   predict()         mean_absolute_error()
                                                                                 mean_squared_error()
                                                                                 r2_score()


1. MAE (Mean Absolute Error):
   The average distance between your model's predictions and the actual numbers. 
   Think of it as: "On average, how far off was my guess?" Lower is better.

2. MSE (Mean Squared Error):
   Takes each prediction error and squares it before taking the average. 
   Squaring small errors keeps them small (e.g., 0.5^2 = 0.25), but squaring 
   big errors makes them huge (e.g., 5^2 = 25). This acts as a harsh penalty 
   for large, glaring mistakes. Lower is better.

   It first squares every individual error, and then takes the average (mean) of those squared values. 
   It is not simply the square of the MAE.

3. R² Score (Coefficient of Determination):
   A grade from 0 to 1 (or 0% to 100%) showing how well your model explains 
   the pattern in the data. A score of 1.0 means a perfect model that predicts 
   every single point correctly.

===============================================================================
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)

print_section("Sample 1")
# 1a. Sample 1 ground truth and predicted values
y_true = np.array([3.0, -0.5, 2.0, 7.0])
y_pred = np.array([2.5, 0.0, 2.0, 8.0])

# 2. Calculate regression metrics using Scikit-Learn
mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)

# 3. Display the results
print(f"MAE: {mae:.4f}")  
print(f"MSE: {mse:.4f}")  
print(f"R2 : {r2:.4f}")  

# ====================================================
print_section("Sample 2")
# 1b. Sample 2 ground truth and predicted values
y_true2 = np.array([10.0, 5.5, -1.0, 14.0])
y_pred2 = np.array([8.5, 6.0, -0.5, 12.0])

# 2. Calculate regression metrics using Scikit-Learn
mae2 = mean_absolute_error(y_true2, y_pred2)
mse2 = mean_squared_error(y_true2, y_pred2)
r22 = r2_score(y_true2, y_pred2)

# 3. Display the results
print(f"MAE: {mae2:.4f}")  
print(f"MSE: {mse2:.4f}")  
print(f"R2 : {r22:.4f}")  
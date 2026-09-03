"""
===============================================================================
Core Mathematical Regression Models: Ordinary Least Squares (OLS) & Metrics
===============================================================================
This script demonstrates:
1. Loading the continuous Diabetes dataset from Scikit-Learn.
2. Fitting an Ordinary Least Squares (OLS) Linear Regression model.
3. Extracting learned parameters (Coefficients / Weights and Intercept / Bias).
4. Evaluating predictions using MSE, MAE, and R-squared (R²) metrics.
5. In-depth mathematical and conceptual explanation of regression metrics.

Workflow:
  Load Data  -->  Train/Test Split  -->  Create Model --->  Fit OLS Model  -->  Predict Target  --> Score/Error
  load_diabetes   train_test_split       LinearRegression   fit()              predict              mean_absolute_error
                                                                                                    mean_squared_error/r2_score

===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Loading Dataset & Preparing Train/Test Splits")

    # Load the Diabetes dataset (Predicting disease progression, continuous target)
    diabetes = load_diabetes(as_frame=True)
    X = diabetes.data
    y = diabetes.target  # Continuous target (quantitative measure of disease progression)

    # Split into 80% Training and 20% Testing sets
    # Note: stratify is NOT used here because 'y' is a continuous target variable, not categorical.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    print(f"Dataset Features : {X.shape[1]} features")
    print(f"Train Dataset    : {X_train.shape[0]} samples")
    print(f"Test Dataset     : {X_test.shape[0]} samples")
    print(f"Target Range (y) : Min = {y.min():.1f}, Max = {y.max():.1f}, Mean = {y.mean():.1f}")

    # =========================================================================
    # STEP 2: Train Ordinary Least Squares (LinearRegression) Model
    # =========================================================================
    print_section("2. Fitting Ordinary Least Squares (LinearRegression)")

    # CONCEPTUAL / MATHEMATICAL MECHANICS OF OLS:
    # - Model equation: 
    # y = w. X + b for a single feature
    # y =  w_1 . x_1 + w_2. x_2 + ... + w_n. x_n + b for multiple features
    # - Objective: Minimize the Residual Sum of Squares (RSS):
    #   RSS = sum( (y_i - y_hat_i)^2 )
    # - LinearRegression computes exact closed-form analytical solutions using
    #   Singular Value Decomposition (SVD) or Normal Equation: w = (X^T * X)^(-1) * X^T * y.

    model = LinearRegression()

    # Fit OLS on training data
    model.fit(X_train, y_train)

    print("\n[Model Parameter Estimation Completed]")
    print(f"Intercept (Bias term 'b') : {model.intercept_:.4f}")
    print("\nFeature Coefficients (Weights 'w'):")
    coef_df = pd.DataFrame(
        {"Feature": X.columns, "Coefficient": model.coef_}
    ).sort_values(by="Coefficient", key=abs, ascending=False)
    print(coef_df.to_string(index=False))
    # print("model.intercept_", type(model.intercept_))
    # print("model.coef_", type(model.coef_))
    # print("X.columns", type(X.columns))
    

    # =========================================================================
    # STEP 3: Generate Predictions
    # =========================================================================
    print_section("3. Generating Predictions on Unseen Test Set")

    # Pass unseen test features to obtain continuous target estimates (y_pred)
    y_pred = model.predict(X_test)

    # Display sample predictions vs ground truth
    sample_comparison = pd.DataFrame(
        {
            "Actual Disease Progression (y_test)": y_test.values[:5],
            "Predicted Value (y_pred)": y_pred[:5],
            "Residual Error (y - y_hat)": y_test.values[:5] - y_pred[:5],
        }
    )
    # Rounds all numerical values in a pandas DataFrame to two decimal places and 
    # then converts the entire table into a plain text, console-friendly string
    print("\n[Sample Predictions vs Ground Truth (First 5 Rows)]")
    print(sample_comparison.round(2).to_string(index=False))
    

    # =========================================================================
    # STEP 4: Compute & Interpret Goodness-of-Fit Error Metrics
    # =========================================================================
    print_section("4. Structural Goodness-of-Fit Metric Evaluation")

    # -------------------------------------------------------------------------
    # 1. MEAN ABSOLUTE ERROR (MAE)
    # -------------------------------------------------------------------------
    # Mathematical Formula: MAE = (1 / n) * sum( |y_i - y_hat_i| )
    # Conceptual Meaning:
    # - Calculates the average absolute magnitude of errors across all test samples.
    # - Linear penalty: An error of 20 is exactly twice as bad as an error of 10.
    # - Interpretation: Measured in the EXACT SAME UNITS as the target variable (y).
    # - Advantage: Robust to outliers compared to MSE.
    # -------------------------------------------------------------------------
    mae = mean_absolute_error(y_test, y_pred)

    # -------------------------------------------------------------------------
    # 2. MEAN SQUARED ERROR (MSE) & ROOT MEAN SQUARED ERROR (RMSE)
    # -------------------------------------------------------------------------
    # Mathematical Formula: MSE = (1 / n) * sum( (y_i - y_hat_i)^2 )
    # Conceptual Meaning:
    # - Calculates the average squared difference between true and predicted values.
    # - Quadratic penalty: Because errors are squared, large errors are penalized exponentially heavier.
    # - RMSE = sqrt(MSE): Converts units back to the original target scale for easier interpretation.
    # - Advantage: Differentiable everywhere, making it ideal for optimization loss functions.
    # -------------------------------------------------------------------------
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    # -------------------------------------------------------------------------
    # 3. R-SQUARED SCORE (R² / Coefficient of Determination)
    # -------------------------------------------------------------------------
    # Mathematical Formula: R² = 1 - ( Sum of Squared Residuals / Total Sum of Squares )
    #                       R² = 1 - [ sum( (y_i - y_hat_i)^2 ) / sum( (y_i - y_mean)^2 ) ]
    # Conceptual Meaning:
    # - Measures the proportion of variance in the dependent variable (y) that is predictable
    #   from the independent features (X).
    # - Scale:
    #   * R² = 1.0  -> Perfect model predictions (0 error).
    #   * R² = 0.0  -> Model performs no better than predicting the mean value of y.
    #   * R² < 0.0  -> Model is worse than a horizontal line predicting the mean target value!
    # -------------------------------------------------------------------------
    r2 = r2_score(y_test, y_pred)

    print(f"  Mean Absolute Error (MAE)  : {mae:.4f}")
    print(f"  Mean Squared Error (MSE)   : {mse:.4f}")
    print(f"  Root Mean Squared Error    : {rmse:.4f}")
    print(f"  R-Squared Score (R²)       : {r2:.4f}  ({r2 * 100:.2f}% variance explained)")

    print("\n" + "=" * 75)
    print("  SUMMARY FOR REGRESSION METRICS SELECTION")
    print("=" * 75)
    print("  1. MAE: Use when you want an intuitive error unit and want to treat all error sizes equally.")
    print("  2. MSE / RMSE: Use when large errors/outliers are catastrophic in production and must be heavily penalized.")
    print("  3. R² Score: Use to explain the overall goodness-of-fit relative to a dummy baseline model.")
    print("=" * 75)


if __name__ == "__main__":
    main()

"""
===========================================================================
  1. LOADING DATASET & PREPARING TRAIN/TEST SPLITS
===========================================================================
Dataset Features : 10 features
Train Dataset    : 353 samples
Test Dataset     : 89 samples
Target Range (y) : Min = 25.0, Max = 346.0, Mean = 152.1

===========================================================================
  2. FITTING ORDINARY LEAST SQUARES (LINEARREGRESSION)
===========================================================================

[Model Parameter Estimation Completed]
Intercept (Bias term 'b') : 151.3456

Feature Coefficients (Weights 'w'):
Feature  Coefficient
     s1  -814.126233
     s2   492.802112
    bmi   541.341062
    s5    464.256285
     bp   389.062164
    s4    238.860162
    sex  -237.511736
    s3    158.019011
    s6     65.666874
    age   -38.384232

===========================================================================
  3. GENERATING PREDICTIONS ON UNSEEN TEST SET
===========================================================================

[Sample Predictions vs Ground Truth (First 5 Rows)]
 Actual Disease Progression (y_test)  Predicted Value (y_pred)  Residual Error (y - y_hat)
                                139.0                    206.12                      -67.12
                                 93.0                     72.82                       20.18
                                 91.0                    103.78                      -12.78
                                259.0                    182.20                       76.80
                                 84.0                    113.12                      -29.12

===========================================================================
  4. STRUCTURAL GOODNESS-OF-FIT METRIC EVALUATION
===========================================================================
  Mean Absolute Error (MAE)  : 42.7955
  Mean Squared Error (MSE)   : 2900.1936
  Root Mean Squared Error    : 53.8534
  R-Squared Score (R²)       : 0.4526  (45.26% variance explained)

===========================================================================
  SUMMARY FOR REGRESSION METRICS SELECTION
===========================================================================
  1. MAE: Use when you want an intuitive error unit and want to treat all error sizes equally.
  2. MSE / RMSE: Use when large errors/outliers are catastrophic in production and must be heavily penalized.
  3. R² Score: Use to explain the overall goodness-of-fit relative to a dummy baseline model.
==========================================================================="""    
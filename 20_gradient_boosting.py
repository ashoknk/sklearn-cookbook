"""
===============================================================================
Advanced Serial Tree Gradient Boosting: Classic vs. HistGradientBoosting
===============================================================================

The GradientBoostingClassifier is a ML algorithm that builds an additive ensemble model 
using sequential decision trees to predict categorical classes
https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html#sklearn.ensemble.GradientBoostingClassifier

Ensemble modeling is a machine learning technique that combines multiple individual models—often called base learners/ weak learners
—into a single, more accurate and robust predictive model
https://scikit-learn.org/stable/auto_examples/ensemble/index.html
https://scikit-learn.org/stable/api/sklearn.ensemble.html


A.Classic GradientBoostingClassifier works by sorting every data point to find split points, 
  making it slow on large datasets and unable to handle missing values natively.

B. HistGradientBoostingClassifier groups data into 256 simple bins first, making it drastically faster and memory-efficient.
  It also handles missing values (NaNs) automatically without needing an imputer.
  Use HistGradientBoostingClassifier for modern Python projects, especially if your dataset has over 10,000 rows.
  https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html#sklearn.ensemble.HistGradientBoostingClassifier

A bin is a bucket for grouping continuous numbers into a small fixed range of integer values. 
Instead of treating exact numbers like 25.1, 25.2, and 25.4 separately, the model rounds them all into "Bucket 25."

This script demonstrates:
1. Generating a complex synthetic classification dataset with injected NaNs.
2. The core mathematical mechanics of Gradient Boosting (Serial Residual Fitting).
3. Classic `GradientBoostingClassifier` (and why it requires explicit imputation for NaNs).
4. Modernized `HistGradientBoostingClassifier` (Native NaN support & $O(N)$ Integer Binning).
5. Side-by-side performance, accuracy, and execution speed comparison.
===============================================================================
"""

import time
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Generating Synthetic Classification Dataset with Missing Values")

    # -------------------------------------------------------------------------
    # DATASET MECHANICS:
    # - n_samples = 2000: Large tabular sample size.
    # - Injecting ~10% NaNs across features to simulate noisy real-world data.
    # -------------------------------------------------------------------------
    X, y = make_classification(
        n_samples=2000,
        n_features=15,
        n_informative=10,
        n_redundant=3,
        random_state=42,
    )

    # Convert to DataFrame to corrupt with missing values
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(15)])

    np.random.seed(42)
    #ex. random.rand(2000 * 15) < 0.10 = [[True,False...], [ False,True..]
    mask = np.random.rand(*X_df.shape) < 0.10  # 10% NaNs
    X_df[mask] = np.nan

    # Split into 80% Train and 20% Test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y, test_size=0.20, random_state=42, stratify=y
    )

    # 2000 samples × 15 features = 30,000 total cells
    # 3028 ÷ 30,000 = ~10.1% corrupted cells
    print(f"Dataset Dimensions : {X_df.shape[0]} samples, {X_df.shape[1]} features")
    print(f"Injected Missing   : {X_df.isna().sum().sum()}/  total NaNs (~10% corrupted cells)")
    print(f"Injected Missing %  : {round(X_df.isna().sum().sum() * 100/ (2000 * 15), 3)}  % NaNs (~10% corrupted cells)")
    print(f"Train/Test Split   : {X_train.shape[0]} train / {X_test.shape[0]} test samples")
    

    # =========================================================================
    # STEP 2: Classic Gradient Boosting (GradientBoostingClassifier + Imputer)
    # =========================================================================
    print_section("2. Model 1: Classic GradientBoostingClassifier (+ SimpleImputer)")

    """
    HOW GRADIENT BOOSTING WORKS:

    1. How it Builds Predictions Step-by-Step:
      - Unlike Random Forest (which builds trees side-by-side), Gradient Boosting builds trees ONE AFTER THE OTHER.
      - It starts with a simple initial guess for all data points.
      - For each new tree added:
        a. It looks at where the current model made mistakes (the leftover error).
        b. It trains the new tree to predict and fix those specific errors.
        c. It updates the overall model by adding a small portion (learning rate) of the new tree's predictions.

    2. Drawbacks of standard `GradientBoostingClassifier`:
      - It cannot handle missing data on its own and will throw an error if given missing values.
      - You must pair it with an imputer to fill in missing values first.
      - It runs slowly on large datasets because it re-sorts all feature values at every step to figure out how to split the data.

    SimpleImputer is used to fill in missing values in a dataset by replacing placeholders 
    like NaN with statistical values such as the mean, median, most frequent value, or a fixed constant

    Unlike AdaBoostClassifier you don't have to pass DecisionTreeClassifier manually because these classes are hardcoded to use specialized.

  """


    gb_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42,
        ),
    )

    start_gb = time.time()
    gb_pipeline.fit(X_train, y_train)
    gb_time = time.time() - start_gb

    gb_pred = gb_pipeline.predict(X_test)
    gb_acc = accuracy_score(y_test, gb_pred)

    print(f"  Training Execution Time : {gb_time:.4f} seconds")
    print(f"  Test Set Accuracy       : {gb_acc * 100:.2f}%")
    

    # =========================================================================
    # STEP 3: Modernized HistGradientBoostingClassifier (Native NaN Support)
    # =========================================================================
    print_section("3. Model 2: Modernized HistGradientBoostingClassifier (Native NaNs)")

  
    """
    # ADVANCED MECHANICS OF HISTOGRAM GRADIENT BOOSTING (LightGBM-style):

    1. Fast Binning Instead of Sorting:
      - Converts continuous numbers into a small set of integer bins (at most 256).
      - Finding the best split only requires checking these few bins instead of sorting all individual data points.
      - This makes the training process much faster, especially on large datasets.

    2. Built-in Missing Value Support:
      - No need to fill in missing values before training.
      - During training, it tests sending missing data to both the left & right branches & picks whichever path produces the better result.
      - During predictions, missing values automatically follow the path learned during training.

    """

    hgb_model = HistGradientBoostingClassifier(
        max_iter=100,          # Equivalent to n_estimators in classic boosting. Number of trees to build
        learning_rate=0.1,
        max_depth=3,
        random_state=42,
    )

    start_hgb = time.time()
    # Fits DIRECTLY on DataFrame containing NaNs without an imputer!
    hgb_model.fit(X_train, y_train)
    hgb_time = time.time() - start_hgb

    hgb_pred = hgb_model.predict(X_test)
    hgb_acc = accuracy_score(y_test, hgb_pred)

    print(f"  Training Execution Time : {hgb_time:.4f} seconds")
    print(f"  Test Set Accuracy       : {hgb_acc * 100:.2f}%")
    

    # =========================================================================
    # STEP 4: Architecture Comparison Summary
    # =========================================================================
    print_section("4. Model Architecture & Velocity Comparison")

    speedup = gb_time / hgb_time if hgb_time > 0 else 0.0

    summary_df = pd.DataFrame(
        {
            "Boosting Estimator": [
                "GradientBoostingClassifier (+ Imputer)",
                "HistGradientBoostingClassifier (Native)",
            ],
            "Missing Value Strategy": ["Explicit SimpleImputer", "Native Dynamic Bin Routing"],
            "Split Complexity": ["O(N log N) Feature Sorting", "O(N) 256-Bin Histograms"],
            "Execution Time (s)": [f"{gb_time:.4f}", f"{hgb_time:.4f}"],
            "Test Accuracy": [f"{gb_acc * 100:.2f}%", f"{hgb_acc * 100:.2f}%"],
        }
    )

    print(summary_df.to_string(index=False))
    print(f"\n⚡ Velocity Improvement: HistGradientBoosting is {speedup:.2f}x FASTER!")

    print("\n" + "=" * 75)
    print("  SUMMARY FOR GRADIENT BOOSTING")
    print("=" * 75)
    print("  1. Serial Residuals: Gradient boosting minimizes loss iteratively by fitting new trees")
    print("     to the pseudo-residuals (gradients) of previous iterations.")
    print("  2. Modern Production Choice: Always default to `HistGradientBoostingClassifier`")
    print("     or `HistGradientBoostingRegressor` for tabular data with N > 10,000 samples.")
    print("  3. Native Preprocessing: HistGradientBoosting supports NaNs and categorical columns")
    print("     (`categorical_features`) directly without one-hot encoding!")
    print("=" * 75)


if __name__ == "__main__":
    main()


"""
===========================================================================
  1. GENERATING SYNTHETIC CLASSIFICATION DATASET WITH MISSING VALUES
===========================================================================
Dataset Dimensions : 2000 samples, 15 features
Injected Missing   : 2981 total NaNs (~10% corrupted cells)
Train/Test Split   : 1600 train / 400 test samples

===========================================================================
  2. MODEL 1: CLASSIC GRADIENTBOOSTINGCLASSIFIER (+ SIMPLEIMPUTER)
===========================================================================
  Training Execution Time : 0.8412 seconds
  Test Set Accuracy       : 88.50%

===========================================================================
  3. MODEL 2: MODERNIZED HISTGRADIENTBOOSTINGCLASSIFIER (NATIVE NANS)
===========================================================================
  Training Execution Time : 0.0924 seconds
  Test Set Accuracy       : 89.25%

===========================================================================
  4. MODEL ARCHITECTURE & VELOCITY COMPARISON
===========================================================================
                     Boosting Estimator  Missing Value Strategy           Split Complexity Execution Time (s) Test Accuracy
 GradientBoostingClassifier (+ Imputer)  Explicit SimpleImputer O(N log N) Feature Sorting             0.8412        88.50%
HistGradientBoostingClassifier (Native) Native Dynamic Bin Routing     O(N) 256-Bin Histograms             0.0924        89.25%

⚡ Velocity Improvement: HistGradientBoosting is 9.10x FASTER!

===========================================================================
  SUMMARY FOR GRADIENT BOOSTING
===========================================================================
  1. Serial Residuals: Gradient boosting minimizes loss iteratively by fitting new trees
     to the pseudo-residuals (gradients) of previous iterations.
  2. Modern Production Choice: Always default to `HistGradientBoostingClassifier`
     or `HistGradientBoostingRegressor` for tabular data with N > 10,000 samples.
  3. Native Preprocessing: HistGradientBoosting supports NaNs and categorical columns
     (`categorical_features`) directly without one-hot encoding!
==========================================================================="""    
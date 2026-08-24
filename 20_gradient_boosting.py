"""
===============================================================================
Advanced Serial Tree Gradient Boosting: Classic vs. HistGradientBoosting
===============================================================================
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
    mask = np.random.rand(*X_df.shape) < 0.10  # 10% NaNs
    X_df[mask] = np.nan

    # Split into 80% Train and 20% Test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"Dataset Dimensions : {X_df.shape[0]} samples, {X_df.shape[1]} features")
    print(f"Injected Missing   : {X_df.isna().sum().sum()} total NaNs (~10% corrupted cells)")
    print(f"Train/Test Split   : {X_train.shape[0]} train / {X_test.shape[0]} test samples")

    # =========================================================================
    # STEP 2: Classic Gradient Boosting (GradientBoostingClassifier + Imputer)
    # =========================================================================
    print_section("2. Model 1: Classic GradientBoostingClassifier (+ SimpleImputer)")

    # MATHEMATICAL & CONCEPTUAL MECHANICS OF GRADIENT BOOSTING:
    #
    # 1. Serial Residual Optimization (Gradient Descent in Function Space):
    #    - Unlike Random Forest (parallel bagging), Gradient Boosting builds trees SERIALLY.
    #    - Iteration 0: Starts with a constant base prediction F_0(x) (e.g., log-odds of target).
    #    - Iteration m (1 to M):
    #      a. Compute pseudo-residuals (negative gradient of the loss function):
    #         r_im = - [ ∂L(y_i, F(x_i)) / ∂F(x_i) ]_{F = F_{m-1}}
    #      b. Fit a decision tree h_m(x) to predict these residual errors r_im.
    #      c. Update model: F_m(x) = F_{m-1}(x) + (learning_rate * h_m(x)).
    #
    # 2. Limitations of Classic `GradientBoostingClassifier`:
    #    - Does NOT support missing values (NaNs) natively; fails if passed raw NaNs.
    #    - Must wrap inside a Pipeline with `SimpleImputer`.
    #    - Slow sorting: At EVERY node, it sorts floating-point feature values to find best splits
    #      with time complexity O(N * D * log(N)).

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

    # ADVANCED MECHANICS OF HISTOGRAM GRADIENT BOOSTING (LightGBM-style):
    #
    # 1. Integer-Valued Histogram Binning ($O(N)$ Velocity):
    #    - Discretizes continuous floating-point features into max 256 integer-valued bins (uint8).
    #    - Splitting nodes requires evaluating at most 256 bin thresholds rather than sorting
    #      all N individual continuous data values!
    #    - Slashes computational complexity from O(N * log N) to O(N)!
    #
    # 2. Native Missing Value (NaN) Handling:
    #    - NO IMPUTER NEEDED!
    #    - During node split evaluations, NaNs are dynamically assigned to whichever child branch
    #      (left or right) minimizes overall loss.
    #    - At prediction time, missing values follow the learned default NaN split paths.

    hgb_model = HistGradientBoostingClassifier(
        max_iter=100,          # Equivalent to n_estimators in classic boosting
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
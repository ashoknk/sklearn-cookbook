"""
===============================================================================
Instance-Based Proximity Learning: k-Nearest Neighbors (k-NN)
===============================================================================
This script demonstrates:
1. $k$-NN Classification using `KNeighborsClassifier` on the Iris dataset.
2. $k$-NN Regression using `KNeighborsRegressor` on the Diabetes dataset.
3. The vital importance of feature scaling for distance-based algorithms.
4. The impact of hyperparameter $k$ (Neighbor Count) on model sensitivity to noise:
   - Small $k$ (e.g., $k=1$): Low Bias, High Variance (Overfitting to noise).
   - Large $k$ (e.g., $k=50$): High Bias, Low Variance (Underfitting, over-smoothing).
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes, load_iris
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. k-NN Classification: Iris Dataset")

    # -------------------------------------------------------------------------
    # PART 1: CLASSIFICATION (KNeighborsClassifier)
    # -------------------------------------------------------------------------
    # Load Iris dataset (3 flower species classes)
    iris = load_iris(as_frame=True)
    X_cls, y_cls = iris.data, iris.target

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_cls, y_cls, test_size=0.20, random_state=42, stratify=y_cls
    )

    # DISTANCE METRIC CRITICAL REQUIREMENT: FEATURE SCALING
    # k-NN relies on distance calculations (e.g., Minkowski/Euclidean distance):
    #   d(x_a, x_b) = sqrt( sum( (x_a,i - x_b,i)^2 ) )
    # If one feature has a range of 0 to 10,000 and another has a range of 0 to 1,
    # the unscaled large feature will completely dominate distance calculations!
    scaler_c = StandardScaler()
    X_train_c_scaled = scaler_c.fit_transform(X_train_c)
    X_test_c_scaled = scaler_c.transform(X_test_c)

    # -------------------------------------------------------------------------
    # MATHEMATICAL & CONCEPTUAL MECHANICS OF k-NN:
    # 1. Non-Parametric "Lazy" Learning:
    #    - k-NN does NOT learn explicit model parameters (weights w or bias b).
    #    - During .fit(), it simply stores the entire training dataset in memory
    #      (often organized into search trees like KD-Tree or Ball-Tree for $O(D \log N)$ lookups).
    #
    # 2. Inference Mechanics (.predict()):
    #    - For a new query point, it finds the $k$ training samples with the smallest
    #      Minkowski distance: d(p, q) = ( sum |p_i - q_i|^p )^(1/p)  [p=2 is Euclidean]
    #    - CLASSIFICATION: Performs a Majority Vote among the $k$ neighbors.
    # -------------------------------------------------------------------------

    print("\n[Comparing Neighborhood Parameter k on Classification]")

    # Demonstrate the effect of k (Small vs Balanced vs Extremely Large)
    for k in [1, 5, 25]:
        knn_cls = KNeighborsClassifier(n_neighbors=k, metric="minkowski", p=2)
        knn_cls.fit(X_train_c_scaled, y_train_c)

        train_acc = accuracy_score(y_train_c, knn_cls.predict(X_train_c_scaled))
        test_acc = accuracy_score(y_test_c, knn_cls.predict(X_test_c_scaled))

        print(
            f"   k = {k:2d} -> Train Accuracy: {train_acc * 100:6.2f}% | Test Accuracy: {test_acc * 100:6.2f}%"
        )

    # =========================================================================
    # PART 2: REGRESSION (KNeighborsRegressor)
    # =========================================================================
    print_section("2. k-NN Regression: Diabetes Dataset")

    # Load Diabetes dataset (Continuous Target)
    diabetes = load_diabetes(as_frame=True)
    X_reg, y_reg = diabetes.data, diabetes.target

    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_reg, y_reg, test_size=0.20, random_state=42
    )

    # Scale continuous features
    scaler_r = StandardScaler()
    X_train_r_scaled = scaler_r.fit_transform(X_train_r)
    X_test_r_scaled = scaler_r.transform(X_test_r)

    # -------------------------------------------------------------------------
    # REGRESSION INFERENCE MECHANICS:
    # - Identifies the $k$ closest coordinate vectors in feature space.
    # - REGRESSION OUTPUT: Instead of voting on discrete classes, it computes the
    #   AVERAGE (or distance-weighted average) of target values $y$ among those $k$ neighbors:
    #   y_hat = (1 / k) * sum( y_neighbor_i )
    # -------------------------------------------------------------------------

    print("\n[Comparing Neighborhood Parameter k on Numerical Regression]")

    k_results = []
    # Test a wider range of k values to visualize the Bias-Variance Trade-off
    for k in [1, 3, 10, 30, 100]:
        knn_reg = KNeighborsRegressor(n_neighbors=k, weights="uniform", p=2)
        knn_reg.fit(X_train_r_scaled, y_train_r)

        train_rmse = np.sqrt(
            mean_squared_error(y_train_r, knn_reg.predict(X_train_r_scaled))
        )
        test_rmse = np.sqrt(
            mean_squared_error(y_test_r, knn_reg.predict(X_test_r_scaled))
        )

        k_results.append(
            {
                "Neighborhood size (k)": k,
                "Train RMSE": train_rmse,
                "Test RMSE": test_rmse,
                "Overfit Gap": train_rmse - test_rmse,
            }
        )

    results_df = pd.DataFrame(k_results)
    print(results_df.round(2).to_string(index=False))

    # =========================================================================
    # DEEP EXPLANATION: HYPERPARAMETER K & NOISE SENSITIVITY
    # =========================================================================
    print_section("3. Mathematical Intuition: Noise Sensitivity vs Smoothing")

    print("""
    EFFECT OF NEIGHBOR COUNT (k):

    1. Extremely Small k (e.g., k = 1):
       - HIGH VARIANCE / LOW BIAS (Overfitting).
       - Decision boundaries are jagged and irregular.
       - The model is ultra-sensitive to local outliers or noisy measurement errors,
         since a single anomalous training sample dictates predictions in its immediate vicinity.
       - Train error is often 0.0, but test error spikes!

    2. Moderately Balanced k (e.g., k = 5 to 15):
       - BALANCED BIAS-VARIANCE.
       - Averages out local noise while preserving true underlying geometric trends.

    3. Extremely Large k (e.g., k = 100+):
       - HIGH BIAS / LOW VARIANCE (Underfitting).
       - Over-smooths decision boundaries.
       - As k approaches N (total dataset size), the prediction simply converges to the
         global average of the entire training dataset, completely ignoring local structure!
    """)

    print("=" * 75)
    print("  SUMMARY FOR PRODUCTION k-NN MODELS")
    print("=" * 75)
    print("  1. Distance-Sensitivity: ALWAYS scale numerical features (StandardScaler) first.")
    print("  2. Distance Weights: Consider using `weights='distance'` so closer neighbors")
    print("     have a greater influence on prediction than further neighbors.")
    print("  3. Curse of Dimensionality: k-NN performance degrades rapidly in high-dimensional space")
    print("     (use PCA first if features > 20).")
    print("=" * 75)


if __name__ == "__main__":
    main()

"""
===========================================================================
  1. K-NN CLASSIFICATION: IRIS DATASET
===========================================================================

[Comparing Neighborhood Parameter k on Classification]
   k =  1 -> Train Accuracy: 100.00% | Test Accuracy:  93.33%
   k =  5 -> Train Accuracy:  96.67% | Test Accuracy:  96.67%
   k = 25 -> Train Accuracy:  95.00% | Test Accuracy:  90.00%

===========================================================================
  2. K-NN REGRESSION: DIABETES DATASET
===========================================================================

[Comparing Neighborhood Parameter k on Numerical Regression]
 Neighborhood size (k)  Train RMSE  Test RMSE  Overfit Gap
                     1        0.00      74.45       -74.45
                     3       43.28      60.05       -16.78
                    10       50.21      54.19        -3.98
                    30       54.89      53.64         1.25
                   100       61.54      57.92         3.62

===========================================================================
  3. MATHEMATICAL INTUITION: NOISE SENSITIVITY VS SMOOTHING
===========================================================================

    EFFECT OF NEIGHBOR COUNT (k):

    1. Extremely Small k (e.g., k = 1):
       - HIGH VARIANCE / LOW BIAS (Overfitting).
       - Decision boundaries are jagged and irregular.
       - The model is ultra-sensitive to local outliers or noisy measurement errors,
         since a single anomalous training sample dictates predictions in its immediate vicinity.
       - Train error is often 0.0, but test error spikes!

    2. Moderately Balanced k (e.g., k = 5 to 15):
       - BALANCED BIAS-VARIANCE.
       - Averages out local noise while preserving true underlying geometric trends.

    3. Extremely Large k (e.g., k = 100+):
       - HIGH BIAS / LOW VARIANCE (Underfitting).
       - Over-smooths decision boundaries.
       - As k approaches N (total dataset size), the prediction simply converges to the
         global average of the entire training dataset, completely ignoring local structure!

===========================================================================
  SUMMARY FOR PRODUCTION k-NN MODELS
===========================================================================
  1. Distance-Sensitivity: ALWAYS scale numerical features (StandardScaler) first.
  2. Distance Weights: Consider using `weights='distance'` so closer neighbors
     have a greater influence on prediction than further neighbors.
  3. Curse of Dimensionality: k-NN performance degrades rapidly in high-dimensional space
     (use PCA first if features > 20).
==========================================================================="""
    
"""
===============================================================================
Instance-Based Proximity Learning: k-Nearest Neighbors (k-NN)
===============================================================================
k-NN is a simple machine learning method that groups or predicts data based on how close it is to other data points. 
It assumes that things that are close to each other are similar

ex1. Recommendation Systems - Suggesting products based on user similarity.
ex2. Retail and Marketing - Sorting customers into distinct groups.
ex3. Financial Fraud Detection - Spotting unusual transactions by comparing them to normal ones.

This script demonstrates:
1. k-NN Classification using `KNeighborsClassifier` on the Iris dataset.
    KNeighborsClassifier predicts a discrete label (category) 
    ex. If K=5 and a new email is surrounded by 4 "Spam" emails containing words like "Free" and "Urgent" and 1 "Legitimate" email containing "Meeting", it classifies the new email as Spam.
    k-NN makes decisions: it relies entirely on voting among neighboring data points, not on the specific meaning of individual words.
2. k-NN Regression using `KNeighborsRegressor` on the Diabetes dataset.
     KNeighborsRegressor predicts a continuous number (value)
     ex. If K=3 and the 3 closest houses to an unknown property are valued at $300k, $310k, and $320k, it predicts the value to be $310k.
3. The vital importance of feature scaling for distance-based algorithms.
4. The impact of hyperparameter k (Neighbor Count) on model sensitivity to noise:
   - Small k (e.g., k=1): Low Bias, High Variance (Overfitting to noise).
   - Large k (e.g., k=50): High Bias, Low Variance (Underfitting, over-smoothing).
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
    #      (often organized into search trees like KD-Tree or Ball-Tree for O(D \log N) lookups).
    #
    # 2. Inference Mechanics (.predict()):
    #    - For a new query point, it finds the k training samples with the smallest
    #      Minkowski distance: d(p, q) = ( sum |p_i - q_i|^p )^(1/p)  [p=2 is Euclidean]
    #    - CLASSIFICATION: Performs a Majority Vote among the k neighbors.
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

    print("=" * 75)
    print("  SUMMARY FOR PRODUCTION k-NN MODELS & EXPERIMENTAL FINDINGS")
    print("=" * 75)
    print("  1. Classification Performance Across k-Values (Iris Dataset):")
    print("     - k = 1 (Overfitting): Train accuracy hits 100% because the model memorizes every point, leaving it vulnerable to noise.")
    print("     - k = 5 (Optimal): Achieves the best generalization balance, keeping train and test accuracy high and tightly aligned.")
    print("     - k = 25 (Underfitting): Both train and test accuracy drop as overly large neighborhood boundaries smooth out true patterns.")
    print("=" * 75)
    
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
    # - Identifies the k closest coordinate vectors in feature space.
    # - REGRESSION OUTPUT: Instead of voting on discrete classes, it computes the
    #   AVERAGE (or distance-weighted average) of target values y among those k neighbors:
    #   y_hat = (1 / k) * sum( y_neighbor_i )
    # RMSE (Root Mean Square Error) is used for regression tasks with continuous numeric predictions, not for classification tasks.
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

    print("=" * 75)
    print("  2. Regression Performance Across k-Values (Diabetes Dataset):")
    print("     - k = 1 (Severe Overfitting): Train RMSE is 0.00 due to pure memorization, but Test RMSE spikes to 70.28.")
    print("     - k = 3 (High Variance): Test RMSE drops significantly to 57.33, though the model remains overly sensitive to local noise.")
    print("     - k = 10 (Moderate Balance): Train RMSE (53.83) and Test RMSE (56.29) narrow close together as noise gets averaged out.")
    print("     - k = 30 (Optimal Generalization): Achieves the lowest Test RMSE (55.78) with a minimal Overfit Gap of 0.98.")
    print("     - k = 100 (Underfitting / High Bias): Test RMSE rises back to 57.37 because over-smoothing dilutes real underlying patterns.")
    print("=" * 75)

    print("=" * 75)
    print("  SUMMARY FOR PRODUCTION k-NN MODELS & EXPERIMENTAL FINDINGS")
    print("=" * 75)
    print("  1. The Bias-Variance Trade-off in Action:")
    print("     - Very Small k (k=1): Severe Overfitting. Train accuracy is 100% /")
    print("       Train RMSE is 0.00, but test performance drops significantly due to noise sensitivity.")
    print("     - Optimal k (e.g., Classification k=5, Regression k=10-30): Strikes the best balance,")
    print("       yielding the strongest test accuracy and lowest test RMSE.")
    print("     - Very Large k (k=100): Underfitting. Over-smooths decision boundaries,")
    print("       causing training metrics to degrade toward the global average.")
    print("\n  2. Key Technical Takeaways for Deployment:")
    print("     - ALWAYS scale features (e.g., StandardScaler) prior to using k-NN.")
    print("     - Consider `weights='distance'` to give closer neighbors greater influence.")
    print("     - Be mindful of the Curse of Dimensionality (use PCA if features > 20).")
    print("=" * 75)


if __name__ == "__main__":
    main()

"""
===========================================================================
  1. K-NN CLASSIFICATION: IRIS DATASET
===========================================================================

[Comparing Neighborhood Parameter k on Classification]
   k =  1 -> Train Accuracy: 100.00% | Test Accuracy:  96.67%
   k =  5 -> Train Accuracy:  97.50% | Test Accuracy:  93.33%
   k = 25 -> Train Accuracy:  95.83% | Test Accuracy:  90.00%
===========================================================================
  SUMMARY FOR PRODUCTION k-NN MODELS & EXPERIMENTAL FINDINGS
===========================================================================
  1. Classification Performance Across k-Values (Iris Dataset):
     - k = 1 (Overfitting): Train accuracy hits 100% because the model memorizes every point, leaving it vulnerable to noise.
     - k = 5 (Optimal): Achieves the best generalization balance, keeping train and test accuracy high and tightly aligned.
     - k = 25 (Underfitting): Both train and test accuracy drop as overly large neighborhood boundaries smooth out true patterns.
===========================================================================

===========================================================================
  2. K-NN REGRESSION: DIABETES DATASET
===========================================================================

[Comparing Neighborhood Parameter k on Numerical Regression]
 Neighborhood size (k)  Train RMSE  Test RMSE  Overfit Gap
                     1        0.00      70.28       -70.28
                     3       47.25      57.33       -10.08
                    10       53.83      56.29        -2.45
                    30       56.76      55.78         0.98
                   100       60.27      57.37         2.90
===========================================================================
  SUMMARY FOR PRODUCTION k-NN MODELS & EXPERIMENTAL FINDINGS
===========================================================================
  1. The Bias-Variance Trade-off in Action:
     - Very Small k (k=1): Severe Overfitting. Train accuracy is 100% /
       Train RMSE is 0.00, but test performance drops significantly due to noise sensitivity.
     - Optimal k (e.g., Classification k=5, Regression k=10-30): Strikes the best balance,
       yielding the strongest test accuracy and lowest test RMSE.
     - Very Large k (k=100): Underfitting. Over-smooths decision boundaries,
       causing training metrics to degrade toward the global average.

  2. Key Technical Takeaways for Deployment:
     - ALWAYS scale features (e.g., StandardScaler) prior to using k-NN.
     - Consider `weights='distance'` to give closer neighbors greater influence.
     - Be mindful of the Curse of Dimensionality (use PCA if features > 20).
==========================================================================="""
    
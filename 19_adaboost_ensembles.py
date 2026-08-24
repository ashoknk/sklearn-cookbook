"""
===============================================================================
Sequential Ensemble Adjustments: Adaptive Boosting (AdaBoost)
===============================================================================
This script demonstrates:
1. Training an AdaBoostClassifier using decision stumps (1-split trees).
2. The mathematical and conceptual mechanics of adaptive sample reweighting.
3. How weak learners sequentially focus on previous errors to build a strong model.
4. Evaluating performance gains compared to a single decision stump.
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Loading Breast Cancer Dataset & Preparing Data")

    # Load Breast Cancer dataset (Binary Classification)
    cancer = load_breast_cancer(as_frame=True)
    X, y = cancer.data, cancer.target

    # Stratified split: 80% Train, 20% Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"Dataset Shape : {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Train/Test    : {X_train.shape[0]} train / {X_test.shape[0]} test samples")

    # =========================================================================
    # STEP 2: Baseline Model — A Single Weak Estimator (Decision Stump)
    # =========================================================================
    print_section("2. Baseline: Single Decision Stump (Weak Estimator)")

    # CONCEPTUAL MECHANICS OF A DECISION STUMP:
    # A decision stump is a DecisionTreeClassifier constrained to `max_depth=1`.
    # It makes only a single binary split on a single feature.
    # On its own, it is a "weak learner"—performing only slightly better than random guessing.

    stump = DecisionTreeClassifier(max_depth=1, random_state=42)
    stump.fit(X_train, y_train)

    stump_train_acc = accuracy_score(y_train, stump.predict(X_train))
    stump_test_acc = accuracy_score(y_test, stump.predict(X_test))

    print(f"  Single Stump Train Accuracy : {stump_train_acc * 100:.2f}%")
    print(f"  Single Stump Test Accuracy  : {stump_test_acc * 100:.2f}%")

    # =========================================================================
    # STEP 3: Sequential Adaptive Boosting via AdaBoostClassifier
    # =========================================================================
    print_section("3. Sequential Ensemble: AdaBoostClassifier")

    # MATHEMATICAL & CONCEPTUAL MECHANICS OF ADABOOST (SAMME / AdaBoost.M1):
    #
    # 1. Uniform Initialization of Sample Weights:
    #    - At iteration t = 1, every training sample i is assigned equal weight:
    #      w_i^(1) = 1 / N  (for i = 1, 2, ..., N).
    #
    # 2. Sequential Base Learner Fitting (Iteration t = 1 to M):
    #    a. Train weak learner h_t(x) on training data weighted by w_i^(t).
    #    b. Compute weighted error rate:
    #       e_t = sum_{i: h_t(x_i) != y_i} w_i^(t) / sum_i w_i^(t)
    #    c. Compute estimator weight / voting power (α_t):
    #       α_t = learning_rate * [ ln( (1 - e_t) / e_t ) + ln(K - 1) ]
    #       (where K is the number of classes; for binary, ln(K-1) = 0).
    #       - If error e_t is small, estimator weight α_t is HIGH.
    #       - If error e_t is high (near 0.5), estimator weight α_t is NEAR 0.
    #
    # 3. Adaptive Sample Weight Update (Fixing Mistakes):
    #    - Update weights for the next iteration (t + 1):
    #      w_i^(t+1) = w_i^(t) * exp( α_t * I(h_t(x_i) != y_i) )
    #    - MISCLASSIFIED samples are scaled UP (multiplied by e^α_t > 1).
    #    - CORRECTLY classified samples keep their weight relative to incorrectly classified ones.
    #    - Re-normalize weights so sum(w_i^(t+1)) = 1.
    #
    # 4. Final Weighted Majority Vote Ensembling:
    #    H(x) = argmax_c sum_{t=1}^M α_t * I( h_t(x) == c )

    # In modern Scikit-Learn, base_estimator is passed via `estimator`
    adaboost = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=50,      # Sequential chain of 50 boosted decision stumps
        learning_rate=1.0,    # Shrinks the contribution of each stump (α_t * learning_rate)
        algorithm="SAMME",    # Discrete AdaBoost algorithm using classification outputs
        random_state=42,
    )

    adaboost.fit(X_train, y_train)

    ada_train_acc = accuracy_score(y_train, adaboost.predict(X_train))
    ada_test_acc = accuracy_score(y_test, adaboost.predict(X_test))

    print(f"  AdaBoost Train Accuracy     : {ada_train_acc * 100:.2f}%")
    print(f"  AdaBoost Test Accuracy      : {ada_test_acc * 100:.2f}%")
    print(f"  Estimator Weights (α_t) Max : {np.max(adaboost.estimator_weights_):.4f}")
    print(f"  Estimator Weights (α_t) Min : {np.min(adaboost.estimator_weights_):.4f}")

    # =========================================================================
    # STEP 4: Inspecting Estimator Progression & Comparison
    # =========================================================================
    print_section("4. Performance Progression Across Sequential Boosting Steps")

    # Track how test accuracy evolves as more stumps are sequentially added
    staged_scores = [
        accuracy_score(y_test, y_pred)
        for y_pred in adaboost.staged_predict(X_test)
    ]

    progression_df = pd.DataFrame(
        {
            "Boosting Stages (Trees Added)": [1, 5, 10, 20, 50],
            "Test Set Accuracy": [
                f"{staged_scores[0] * 100:.2f}%",
                f"{staged_scores[4] * 100:.2f}%",
                f"{staged_scores[9] * 100:.2f}%",
                f"{staged_scores[19] * 100:.2f}%",
                f"{staged_scores[49] * 100:.2f}%",
            ],
        }
    )

    print(progression_df.to_string(index=False))

    print("\n" + "=" * 75)
    print("  SUMMARY FOR ADABOOST ENSEMBLES")
    print("=" * 75)
    print("  1. Weak Learners: Uses decision stumps (depth-1 trees) that focus on single splits.")
    print("  2. Sequential Adaptivity: Adjusts sample weights so subsequent trees prioritize previous errors.")
    print("  3. Learning Rate: Controls the step size of weight adjustments to prevent overfitting.")
    print("  4. Noise Sensitivity: Sensitive to outliers/noisy labels, as AdaBoost continuously increases")
    print("     sample weights for persistent misclassifications.")
    print("=" * 75)


if __name__ == "__main__":
    main()

"""
===========================================================================
  1. LOADING BREAST CANCER DATASET & PREPARING DATA
===========================================================================
Dataset Shape : 569 samples, 30 features
Train/Test    : 454 train / 115 test samples

===========================================================================
  2. BASELINE: SINGLE DECISION STUMP (WEAK ESTIMATOR)
===========================================================================
  Single Stump Train Accuracy : 92.29%
  Single Stump Test Accuracy  : 89.57%

===========================================================================
  3. SEQUENTIAL ENSEMBLE: ADABOOSTCLASSIFIER
===========================================================================
  AdaBoost Train Accuracy     : 100.00%
  AdaBoost Test Accuracy      : 96.52%
  Estimator Weights (α_t) Max : 2.4828
  Estimator Weights (α_t) Min : 0.6514

===========================================================================
  4. PERFORMANCE PROGRESSION ACROSS SEQUENTIAL BOOSTING STEPS
===========================================================================
 Boosting Stages (Trees Added) Test Set Accuracy
                             1            89.57%
                             5            93.91%
                            10            94.78%
                            20            95.65%
                            50            96.52%

===========================================================================
  SUMMARY FOR ADABOOST ENSEMBLES
===========================================================================
  1. Weak Learners: Uses decision stumps (depth-1 trees) that focus on single splits.
  2. Sequential Adaptivity: Adjusts sample weights so subsequent trees prioritize previous errors.
  3. Learning Rate: Controls the step size of weight adjustments to prevent overfitting.
  4. Noise Sensitivity: Sensitive to outliers/noisy labels, as AdaBoost continuously increases
     sample weights for persistent misclassifications.
==========================================================================="""    
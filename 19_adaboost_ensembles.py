"""
===============================================================================
Sequential Ensemble Adjustments: Adaptive Boosting (AdaBoost)
===============================================================================

An AdaBoostClassifier builds a strong model by combining many simple, weak models. 
It fixes past mistakes by giving more weight to hard data points in each step

Ensemble modeling is a ML technique that combines multiple individual models—often called base learners/ weak learners—into a single, 
more accurate and robust predictive model
https://scikit-learn.org/stable/auto_examples/ensemble/index.html
https://scikit-learn.org/stable/api/sklearn.ensemble.html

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

    """
    ===============================================================================
    HOW ADABOOST WORKS (SIMPLE CONCEPTUAL BREAKDOWN)
    ===============================================================================

    1. Initialization (Setting Fair Starting Weights):
      - Every row in your dataset starts out with equal importance.
      - No single data point is given special priority at the beginning.

    2. Sequential Model Training & Scoring:
      - Train a simple, weak model (like a 1-split decision tree) on the weighted data.
      - Measure how many mistakes this model makes on the dataset.
      - Give the model a "voting score" based on its accuracy:
        * Models with VERY FEW mistakes get a high voting power.
        * Models with MANY mistakes get near-zero voting power.

    3. Adaptive Weight Update (Fixing Mistakes):
      - Look closely at the data points the current model got wrong.
      - Boost the importance weight on those misclassified data points.
      - Keep the weight of correctly guessed points lower.
      - The next model in line is now forced to focus heavily on solving those 
        hard, previously missed data points.

    4. Final Weighted Majority Vote:
      - When a new, unseen sample comes in, every model in the chain makes a prediction.
      - Instead of a simple "one model, one vote" rule, votes are weighted by each 
        model's accuracy score.
      - Accurate models get a much bigger say in the final prediction than weak ones.
    """
    """
    ===============================================================================
    HOW ADABOOST FIXES MISTAKES AND UPDATES SAMPLE WEIGHTS
    ===============================================================================

    AdaBoost fixes mistakes sequentially using a simple sample reweighting process:

    1. Start Equal:
      - At the beginning, every row in your training set gets the exact same 
        weight (w_i = 1 / N).

    2. Train Stump 1:
      - The first decision stump makes its predictions.

    3. Increase Weight on Mistakes:
      - For every row Stump 1 gets wrong, AdaBoost increases that row's 
        importance weight.
      - For rows it got right, the weight stays lower.

    4. Train Stump 2:
      - The second stump is forced to pay extra attention to the high-weight 
        (previously misclassified) rows.

    5. Repeat:
      - This process repeats sequentially up to 50 times (or n_estimators).

    Data Flow:
    Data Points -> [Stump 1] -> Wrong rows get BIGGER weight -> [Stump 2 focuses on big rows] -> ...
    """

    # In modern Scikit-Learn, base_estimator is passed via `estimator`
    adaboost = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=50,      # Sequential chain of 50 boosted decision stumps i.e.using 50 models
        learning_rate=1.0,    # Shrinks the contribution of each stump (α_t * learning_rate)
        random_state=42,
    )

    adaboost.fit(X_train, y_train)

    ada_train_acc = accuracy_score(y_train, adaboost.predict(X_train))
    ada_test_acc = accuracy_score(y_test, adaboost.predict(X_test))

    # estimator_weights_ - Weights for each estimator in the boosted ensemble.
    print(f"  AdaBoost Train Accuracy     : {ada_train_acc * 100:.2f}%")
    print(f"  AdaBoost Test Accuracy      : {ada_test_acc * 100:.2f}%")
    print(f"  Estimator Weights (α_t) Max : {np.max(adaboost.estimator_weights_):.4f}")
    print(f"  Estimator Weights (α_t) Min : {np.min(adaboost.estimator_weights_):.4f}")
    

    # =========================================================================
    # STEP 4: Inspecting Estimator Progression & Comparison
    # =========================================================================
    print_section("4. Performance Progression Across Sequential Boosting Steps")

    # Track how test accuracy evolves as more stumps are sequentially added
    # staged_predict(X_test) gives you predictions at EVERY stage of the boosting process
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
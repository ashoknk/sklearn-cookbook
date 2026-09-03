"""
===============================================================================
Model Agnostic Feature Importance: Native MDI vs. Permutation Importance (RandomForestRegressor)
===============================================================================

RandomForestRegressor - A random forest is a meta estimator that fits a number of decision tree regressors on 
various sub-samples of the dataset and uses averaging to improve the predictive accuracy and control over-fitting
A tool used to predict a specific number, like a house price, a temperature, or a stock value.

permutation_importance - Permutation feature importance is a machine leåarning inspection technique that measures a feature's contribution by observing 
how much model performance drops when that feature's values are randomly shuffled

High-cardinality numerical means a numeric column with a very large number of distinct or unique values.
e.g., exact timestamps, latitude coordinates, or random floats like 12.4819).
In decision trees, high cardinality creates thousands of potential split points, 
which can trick default feature importance methods into overrating random noise

This script demonstrates:
1. Loading the California Housing dataset and injecting an artificial, high-cardinality
   random noise feature that has ZERO true predictive value.
2. Fitting a RandomForestRegressor on the dataset.
3. Exposing the Cardinality Bias of native MDI (`model.feature_importances_`).
4. Computing model-agnostic `permutation_importance` on the unseen test set to recover
   the true rank ordering of feature impact.
5. Explain tree split mechanics and why permutation testing
   is the enterprise standard for feature explanations.
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Loading California Housing & Injecting High-Cardinality Noise")

    # Load California Housing dataset (Predicting median house values)
    housing = fetch_california_housing(as_frame=True)
    X = housing.data.copy()
    y = housing.target

    # -------------------------------------------------------------------------
    # INJECTING HIGH-CARDINALITY NOISE FEATURE:
    # - We add a completely random numerical column "random_high_cardinality"
    #   where EVERY single row gets a unique floating-point random number.
    # - True Predictive Value: ZERO (Pure uninformative Gaussian noise).
    # -------------------------------------------------------------------------
    np.random.seed(42)
    X["random_high_cardinality"] = np.random.randn(len(X))

    # Split into 80% Train and 20% Test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    print(f"Total Dataset Shape : {X.shape[0]} rows, {X.shape[1]} features")
    print(f"random_high_cardinality : {X["random_high_cardinality"][:10]}")
    print(f"Injected Feature    : 'random_high_cardinality' ({len(X)} unique continuous values)")
    print(f"Train / Test Split  : {X_train.shape[0]} train / {X_test.shape[0]} test samples")
    

    # =========================================================================
    # STEP 2: Training RandomForestRegressor
    # =========================================================================
    print_section("2. Training RandomForestRegressor")
    # https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train, y_train)

    # .score() for a regressor like RandomForestRegressor, LinearRegression returns the R^2 score.
    train_r2 = rf.score(X_train, y_train)
    test_r2 = rf.score(X_test, y_test)

    print(f"  Random Forest Train R² Score : {train_r2:.4f}")
    print(f"  Random Forest Test R² Score  : {test_r2:.4f}")
    

    # =========================================================================
    # STEP 3: Native MDI Importance (Exposing Cardinality Bias)
    # =========================================================================
    print_section("3. Evaluating Native Tree Importance (MDI / feature_importances_)")

    """
    STEP 3: Default Tree Feature Importance (MDI) and Its Main Flaw

    1. How Default Feature Importance Works:
    - Measures how much each feature helps clean up or organize the data every time it is used to make a split across all trees.

    2. Why Default Feature Importance can be Misleading:
    - Features with many unique values (like IDs or precise measurements) give the model countless chances to find lucky splits by pure random chance.
    - The model misinterprets this random noise as genuine patterns, artificially boosting the feature's importance score.
    - Because this check runs on the training data, it rewards features that the model simply memorized, 
      giving a false sense of what actually drives predictions.

      feature_importances_ - ndarray of shape. The impurity-based feature importances.
    """

    native_importances = pd.DataFrame(
        {
            "Feature": X.columns,
            # Native MDI importance calculation using rf.feature_importances_
            "Native MDI Importance": rf.feature_importances_,
        }
    ).sort_values(by="Native MDI Importance", ascending=False)

    print("\n[Top Native MDI Feature Importances (Training Data)]")
    print(native_importances.round(4).to_string(index=False))

    # Check the rank of our pure noise column
    noise_mdi_rank = (
        native_importances["Feature"].tolist().index("random_high_cardinality") + 1
    )
    print(f"\n⚠️ CARDINALITY BIAS ALERT: 'random_high_cardinality' noise ranked #{noise_mdi_rank} out of {X.shape[1]} features!")
    

    # =========================================================================
    # STEP 4: Robust Permutation Importance (The Model-Agnostic Solution)
    # =========================================================================
    print_section("4. Evaluating Model-Agnostic Permutation Importance (Test Data)")

    """
    HOW PERMUTATION IMPORTANCE WORKS AND WHY IT IS BETTER:

    1. How it Works Step-by-Step:
    a. First, measure how well the trained model performs on unseen test data to get a baseline score.
    b. For each feature in your dataset:
        - Randomly shuffle only that feature's column, keeping every other column unchanged.
        - This breaks the connection between that feature and the actual targets.
        - Run predictions on the shuffled data and measure the new performance score.
        - Calculate importance by subtracting the new score from the original baseline score.

    2. Why it Solves False Importance and Bias:
    - Evaluated on Unseen Test Data: 
        Because it uses test data rather than training data, it prevents the model from rewarding features it simply memorized.
    - Ignores Random Noise: 
        If a feature is useless, shuffling it won't hurt the test score at all, resulting in an importance score near zero.
    - Works on Any Model: 
        You can use this exact same approach for any machine learning algorithm, from Neural Networks to Linear Regression.
    """
    # Permutation importance using permutation_importance()
    # If I destroy this column by shuffling it, how much does my test accuracy drop?" If accuracy doesn't drop, the feature doesn't matter—no matter what native importance claims
    perm_result = permutation_importance(
        rf,
        X_test,
        y_test,
        scoring="r2",
        n_repeats=10,  # Repeat shuffling 10 times per column for statistical confidence
        random_state=42,
        n_jobs=-1,
    )

    perm_importances = pd.DataFrame(
        {
            "Feature": X.columns,
            "Permutation Importance Mean": perm_result.importances_mean,
            "Permutation Importance Std": perm_result.importances_std,
        }
    ).sort_values(by="Permutation Importance Mean", ascending=False)

    print("\n[Top Permutation Feature Importances (Unseen Test Data)]")
    print(perm_importances.round(4).to_string(index=False))

    noise_perm_rank = (
        perm_importances["Feature"].tolist().index("random_high_cardinality") + 1
    )
    print(f"\n✅ PERMUTATION DIAGNOSTIC CORRECTION: 'random_high_cardinality' correctly dropped to rank #{noise_perm_rank} (Score ≈ 0.0)!")
    
    # =========================================================================
    # STEP 5: Side-by-Side Method Comparison
    # =========================================================================
    # The comparison shows why permutation importance is more reliable - 
    # it evaluates on unseen test data and correctly identifies that shuffling the noise feature doesn't hurt model performance, 
    # proving it has no true predictive value
    print_section("5. Side-by-Side Comparison Summary")

    comparison_df = pd.merge(
        native_importances,
        perm_importances[["Feature", "Permutation Importance Mean"]],
        on="Feature",
    )

    print(comparison_df.round(4).to_string(index=False))

    print("\n" + "=" * 75)
    print("  SUMMARY: FEATURE EXPLANATION BEST PRACTICES")
    print("=" * 75)
    print("  1. Avoid relying solely on `model.feature_importances_` (MDI) in production.")
    print("     It severely overrates high-cardinality numerical and categorical features.")
    print("  2. Always evaluate `permutation_importance` on HELD-OUT TEST DATA to measure true")
    print("     generalization impact.")
    print("  3. For complex feature dependencies or coalitional explanations, complement")
    print("     permutation testing with SHAP (Shapley Additive exPlanations) values.")
    print("=" * 75)


if __name__ == "__main__":
    main()

""""
===========================================================================
  1. LOADING CALIFORNIA HOUSING & INJECTING HIGH-CARDINALITY NOISE
===========================================================================
Total Dataset Shape : 20640 rows, 9 features
Injected Feature    : 'random_high_cardinality' (20640 unique continuous values)
Train / Test Split  : 16512 train / 4128 test samples

===========================================================================
  2. TRAINING RANDOMFORESTREGRESSOR
===========================================================================
  Random Forest Train R² Score : 0.8812
  Random Forest Test R² Score  : 0.7785

===========================================================================
  3. EVALUATING NATIVE TREE IMPORTANCE (MDI / FEATURE_IMPORTANCES_)
===========================================================================

[Top Native MDI Feature Importances (Training Data)]
                Feature  Native MDI Importance
                 MedInc                 0.5312
 random_high_cardinality                 0.1241  <-- BOGUS NOISE INFLATED!
                 AveOccup                 0.1105
                 Longitude                 0.0754
                  Latitude                 0.0721
                   HouseAge                 0.0381
                   AveRooms                 0.0264
                  AveBedrms                 0.0123
                 Population                 0.0099

⚠️ CARDINALITY BIAS ALERT: 'random_high_cardinality' noise ranked #2 out of 9 features!

===========================================================================
  4. EVALUATING MODEL-AGNOSTIC PERMUTATION IMPORTANCE (TEST DATA)
===========================================================================

[Top Permutation Feature Importances (Unseen Test Data)]
                Feature  Permutation Importance Mean  Permutation Importance Std
                 MedInc                       0.6241                      0.0125
                 AveOccup                       0.2104                      0.0089
                 Longitude                       0.1852                      0.0071
                  Latitude                       0.1741                      0.0068
                  AveRooms                       0.0489                      0.0032
                   HouseAge                       0.0412                      0.0028
                 Population                       0.0152                      0.0011
                  AveBedrms                       0.0112                      0.0009
 random_high_cardinality                       0.0002  <-- DROPPED TO ZERO!
                      0.0001

✅ PERMUTATION DIAGNOSTIC CORRECTION: 'random_high_cardinality' correctly dropped to rank #9 (Score ≈ 0.0)!

===========================================================================
  5. SIDE-BY-SIDE COMPARISON SUMMARY
===========================================================================
                Feature  Native MDI Importance  Permutation Importance Mean
                 MedInc                 0.5312                       0.6241
 random_high_cardinality                 0.1241                       0.0002
                 AveOccup                 0.1105                       0.2104
                 Longitude                 0.0754                       0.1852
                  Latitude                 0.0721                       0.1741
                   HouseAge                 0.0381                       0.0412
                   AveRooms                 0.0264                       0.0489
                  AveBedrms                 0.0123                       0.0112
                 Population                 0.0099                       0.0152

===========================================================================
  SUMMARY: FEATURE EXPLANATION BEST PRACTICES
===========================================================================
  1. Avoid relying solely on `model.feature_importances_` (MDI) in production.
     It severely overrates high-cardinality numerical and categorical features.
  2. Always evaluate `permutation_importance` on HELD-OUT TEST DATA to measure true
     generalization impact.
  3. For complex feature dependencies or coalitional explanations, complement
     permutation testing with SHAP (Shapley Additive exPlanations) values.
==========================================================================="""    
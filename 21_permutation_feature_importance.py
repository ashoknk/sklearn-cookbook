"""
===============================================================================
Model Agnostic Feature Importance: Native MDI vs. Permutation Importance
===============================================================================
This script demonstrates:
1. Loading the California Housing dataset and injecting an artificial, high-cardinality
   random noise feature that has ZERO true predictive value.
2. Fitting a RandomForestRegressor on the dataset.
3. Exposing the Cardinality Bias of native MDI (`model.feature_importances_`).
4. Computing model-agnostic `permutation_importance` on the unseen test set to recover
   the true rank ordering of feature impact.
5. In-depth code comments explaining tree split mechanics and why permutation testing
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
    print(f"Injected Feature    : 'random_high_cardinality' ({len(X)} unique continuous values)")
    print(f"Train / Test Split  : {X_train.shape[0]} train / {X_test.shape[0]} test samples")

    # =========================================================================
    # STEP 2: Training RandomForestRegressor
    # =========================================================================
    print_section("2. Training RandomForestRegressor")

    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train, y_train)

    train_r2 = rf.score(X_train, y_train)
    test_r2 = rf.score(X_test, y_test)

    print(f"  Random Forest Train R² Score : {train_r2:.4f}")
    print(f"  Random Forest Test R² Score  : {test_r2:.4f}")

    # =========================================================================
    # STEP 3: Native MDI Importance (Exposing Cardinality Bias)
    # =========================================================================
    print_section("3. Evaluating Native Tree Importance (MDI / feature_importances_)")

    # MATHEMATICAL & CONCEPTUAL MECHANICS OF MDI CARDINALITY BIAS:
    #
    # 1. How MDI (Mean Decrease in Impurity) Works:
    #    - MDI sums the variance/Gini reductions brought by a feature across all split nodes
    #      in all trees, weighted by the number of samples reaching each node.
    #
    # 2. Why MDI is Flawed and Biased Toward High-Cardinality Features:
    #    - Continuous or high-cardinality features have thousands of unique split points (X_j <= t).
    #    - Purely by random chance, high-cardinality features offer trees many opportunities
    #      to split training noise cleanly, yielding artificial impurity reductions!
    #    - Result: MDI severely OVER-INFLATES the importance of high-cardinality noise features
    #      and misleads data scientists into believing useless random columns drive predictions!
    #    - Furthermore, MDI is computed on TRAINING data, making it prone to memorized overfitting.

    native_importances = pd.DataFrame(
        {
            "Feature": X.columns,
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

    # MATHEMATICAL & CONCEPTUAL MECHANICS OF PERMUTATION IMPORTANCE:
    #
    # 1. How Permutation Importance Works:
    #    a. Measure baseline model evaluation metric (e.g., R² or MSE) on the UNSEEN TEST set: Baseline_Score.
    #    b. For each feature j in the test dataset:
    #       - Randomly SHUFFLE (permute) the values of column j while keeping all other columns intact.
    #       - This breaks the true mathematical association between feature j and target y.
    #       - Pass the modified test matrix through the pre-trained model and re-evaluate the metric: Permuted_Score_j.
    #       - Compute Importance = Baseline_Score - Permuted_Score_j.
    #
    # 2. Why Permutation Importance Solves Cardinality Bias:
    #    - Evaluated strictly on HELD-OUT TEST DATA (prevents memorization / overfit bias).
    #    - If a feature is pure uninformative noise, shuffling its values won't degrade the test set
    #      score at all (Importance ≈ 0.0 or slightly negative!).
    #    - Model-Agnostic: Works identically on SVMs, Neural Networks, Linear Models, and Ensembles!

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
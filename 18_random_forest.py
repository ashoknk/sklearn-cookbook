"""
===============================================================================
Parallel Decision Tree Bagging: RandomForestClassifier & Variance Reduction
===============================================================================

A Random Forest Classifier is a popular machine learning algorithm primarily used 
to predict categorical classes by combining the predictions of multiple individual decision trees. 
Instead of relying on a single tree, it leverages a "wisdom of the crowds" approach where each tree casts a vote, 
and the majority vote determines the final classification

A DecisionTreeClassifier builds a single tree that splits data using explicit rules, 
while a RandomForestClassifier builds an ensemble of many randomized trees and combines their votes

Gini Impurity and Entropy are mathematical metrics used to measure the disorder or randomness within a group of data points.
Reducing them means sorting the data into cleaner, more organized groups so a machine learning model can make accurate predictions.
 Gini Impurity  - The probability of misclassifying a randomly chosen element
 Entropy - measures the level of disorder or information uncertainty.

This script demonstrates:
1. Training a RandomForestClassifier on the Wine dataset.
2. The core mathematical mechanics of Bagging (Bootstrap Aggregating) and Random Subspace Sampling.
3. Tuning critical hyperparameters: `n_estimators`, `max_depth`, and `max_features`.
4. Comparing a single Decision Tree vs. a Random Forest Ensemble to visualize variance reduction.
5. In-depth comments explaining parallel execution (`n_jobs`) and out-of-bag (`oob_score`) evaluation.
===============================================================================
"""

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Loading Wine Dataset & Preparing Train/Test Splits")

    # Load Wine dataset (Multi-class classification: 3 cultivars)
    wine = load_wine(as_frame=True)
    X, y = wine.data, wine.target

    # Split into 75% Train and 25% Test sets using stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    print(f"Dataset Dimensions : {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Train/Test Split   : {X_train.shape[0]} train / {X_test.shape[0]} test samples")
    

    # =========================================================================
    # STEP 2: Single Decision Tree (Baseline High-Variance Model)
    # =========================================================================
    print_section("2. Baseline Model: Single Decision Tree (High Variance)")

    # CONCEPTUAL BACKGROUND:
    # A single deep decision tree has LOW BIAS but HIGH VARIANCE.
    # Small perturbations or noise in the training set can drastically alter the tree structure,
    # leading to unstable generalization performance on unseen test data.

    single_tree = DecisionTreeClassifier(random_state=42)
    single_tree.fit(X_train, y_train)

    tree_train_acc = accuracy_score(y_train, single_tree.predict(X_train))
    tree_test_acc = accuracy_score(y_test, single_tree.predict(X_test))

    print(f"  Single Tree Train Accuracy : {tree_train_acc * 100:.2f}%")
    print(f"  Single Tree Test Accuracy  : {tree_test_acc * 100:.2f}%")
    

    # =========================================================================
    # STEP 3: Random Forest Ensemble (Bagging Mechanics)
    # =========================================================================
    print_section("3. Ensemble Model: RandomForestClassifier (Variance Reduction)")

    # MATHEMATICAL & CONCEPTUAL MECHANICS OF BAGGING & RANDOM FORESTS:
    #
    # 1. Bootstrapping (Bootstrap Aggregating):
    #    - Given a dataset of N samples, each tree in the forest receives a uniform random
    #      sample of size N drawn WITH REPLACEMENT (`bootstrap=True`).
    #    - On average, ~63.2% of unique original samples appear in any single bootstrap sample.
    #    - The remaining ~36.8% left-out samples are called "Out-of-Bag" (OOB) samples.
    #
    # 2. Random Subspace Method (Feature Sampling):
    #    - At EVERY split node inside EVERY tree, the algorithm considers only a random subset of
    #      `max_features` (e.g., sqrt(total_features)).
    #    - WHY? If one feature is overwhelmingly strong, ALL trees in standard bagging would split
    #      on it first, making the trees highly correlated.
    #    - Random feature sampling DECORRELATES the individual base trees!
    #
    # 3. Aggregation & Variance Reduction:
    #    - Variance of ensemble mean = (1/M) * σ² + ((M-1)/M) * ρ * σ²
    #      where M = number of trees, σ² = single tree variance, ρ = average correlation between trees.
    #    - By decorrelating trees (lowering ρ) and increasing M (`n_estimators`), Random Forest
    #      slashes model variance exponentially without increasing bias!
    #
    # 4. Parallel Processing (`n_jobs=-1`):
    #    - Because each decision tree is built completely independently on its own bootstrap sample,
    #      trees can be trained simultaneously across all available CPU cores in parallel!

    rf_model = RandomForestClassifier(
        n_estimators=100,      # Number of trees in the forest
        max_depth=5,           # Limits individual tree depth to curb over-fitting
        max_features="sqrt",   # Randomly samples sqrt(13) ≈ 3 features per split node
        bootstrap=True,        # Enables bootstrap sampling
        oob_score=True,        # Calculates generalization score using Out-of-Bag samples
        n_jobs=-1,             # Parallel execution using all CPU cores
        random_state=42,
    )

    rf_model.fit(X_train, y_train)

    rf_train_acc = accuracy_score(y_train, rf_model.predict(X_train))
    rf_test_acc = accuracy_score(y_test, rf_model.predict(X_test))

    print(f"  Random Forest Train Accuracy : {rf_train_acc * 100:.2f}%")
    print(f"  Random Forest Test Accuracy  : {rf_test_acc * 100:.2f}%")
    print(f"  Out-of-Bag (OOB) Score       : {rf_model.oob_score_ * 100:.2f}%  (Built-in validation score!)")


    # =========================================================================
    # STEP 4: Hyperparameter Sensitivity Analysis
    # =========================================================================
    print_section("4. Impact of Hyperparameter Tuning on Performance")

    # Let's observe how changing n_estimators, max_depth, and max_features alters results

    param_experiments = [
        {"n_estimators": 5,   "max_depth": 2,    "max_features": 1,      "desc": "Underfitted (Small depth & few features)"},
        {"n_estimators": 100, "max_depth": None, "max_features": "sqrt", "desc": "Standard Default (Unconstrained Depth)"},
        {"n_estimators": 200, "max_depth": 4,    "max_features": "log2", "desc": "Tuned Regularized Forest"},
    ]

    exp_results = []
    for exp in param_experiments:
        model = RandomForestClassifier(
            n_estimators=exp["n_estimators"],
            max_depth=exp["max_depth"],
            max_features=exp["max_features"],
            n_jobs=-1,
            random_state=42,
        )
        model.fit(X_train, y_train)

        tr_acc = accuracy_score(y_train, model.predict(X_train))
        te_acc = accuracy_score(y_test, model.predict(X_test))

        exp_results.append(
            {
                "Experiment Config": exp["desc"],
                "n_estimators": exp["n_estimators"],
                "max_depth": str(exp["max_depth"]),
                "max_features": str(exp["max_features"]),
                "Train Acc": f"{tr_acc * 100:.2f}%",
                "Test Acc": f"{te_acc * 100:.2f}%",
            }
        )

    exp_df = pd.DataFrame(exp_results)
    print(exp_df.to_string(index=False))

    
    # =========================================================================
    # STEP 5: Feature Importances
    # =========================================================================
    print_section("5. Ensemble Feature Importances (MDI - Mean Decrease in Impurity)")

    # Random Forest averages the Gini/Entropy impurity reductions across all trees in the forest
    importances = pd.DataFrame(
        {"Feature": X.columns, "Importance": rf_model.feature_importances_}
    ).sort_values(by="Importance", ascending=False)

    print(importances.head(6).to_string(index=False))

    print("\n" + "=" * 75)
    print("  SUMMARY FOR RANDOM FORESTS")
    print("=" * 75)
    print("  1. n_estimators: More trees NEVER cause overfitting; they simply stabilize variance.")
    print("  2. max_features: Set to 'sqrt' for classification, '1.0' (or 1/3) for regression.")
    print("  3. oob_score=True: Provides a free, unbiased cross-validation score without extra splits.")
    print("  4. n_jobs=-1: Always parallelize training across all available CPU cores.")
    print("=" * 75)


if __name__ == "__main__":
    main()

"""
===========================================================================
  1. LOADING WINE DATASET & PREPARING TRAIN/TEST SPLITS
===========================================================================
Dataset Dimensions : 178 samples, 13 features
Train/Test Split   : 133 train / 45 test samples

===========================================================================
  2. BASELINE MODEL: SINGLE DECISION TREE (HIGH VARIANCE)
===========================================================================
  Single Tree Train Accuracy : 100.00%
  Single Tree Test Accuracy  : 88.89%

===========================================================================
  3. ENSEMBLE MODEL: RANDOMFORESTCLASSIFIER (VARIANCE REDUCTION)
===========================================================================
  Random Forest Train Accuracy : 100.00%
  Random Forest Test Accuracy  : 97.78%
  Out-of-Bag (OOB) Score       : 97.74%  (Built-in validation score!)

===========================================================================
  4. IMPACT OF HYPERPARAMETER TUNING ON PERFORMANCE
===========================================================================
                       Experiment Config  n_estimators max_depth max_features Train Acc Test Acc
Underfitted (Small depth & few features)             5         2            1    94.74%   93.33%
Standard Default (Unconstrained Depth)           100      None         sqrt   100.00%   97.78%
        Tuned Regularized Forest           200         4         log2   100.00%  100.00%

===========================================================================
  5. ENSEMBLE FEATURE IMPORTANCES (MDI - MEAN DECREASE IN IMPURITY)
===========================================================================
        Feature  Importance
        proline    0.187312
     flavanoids    0.158421
color_intensity    0.151240
od280/od315_of_diluted_wines    0.134105
        alcohol    0.118902
   hue_intensity    0.071204

===========================================================================
  SUMMARY FOR RANDOM FORESTS
===========================================================================
  1. n_estimators: More trees NEVER cause overfitting; they simply stabilize variance.
  2. max_features: Set to 'sqrt' for classification, '1.0' (or 1/3) for regression.
  3. oob_score=True: Provides a free, unbiased cross-validation score without extra splits.
  4. n_jobs=-1: Always parallelize training across all available CPU cores.
==========================================================================="""    
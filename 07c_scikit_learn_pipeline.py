"""
===============================================================================
The Scikit-Learn Production Backbone: Pipeline & make_pipeline
===============================================================================
This script demonstrates:
1. Constructing explicit Scikit-Learn Pipelines using `Pipeline` (named steps).
2. Constructing concise Scikit-Learn Pipelines using `make_pipeline`.
3. Bundling Imputation, Feature Scaling, and Classification into a single graph.
4. How Pipelines natively eliminate Data Leakage during Cross-Validation.
5. Evaluating end-to-end model performance on test data.

Why Use Pipelines in Scikit-Learn?
-----------------------------------------------------------------------------------
1. Prevent Data Leakage: Guarantees transformers fit strictly on 
   training data and only transform test data, avoiding misleading metrics.
   ex. no  accidentally  .fit_transform() or .fit() on test dat
2. Unified Hyperparameter Tuning: Treats the entire workflow as one estimator,
   allowing joint optimization of preprocessing steps and model parameters.
   ex. test whether StandardScaler() or MinMaxScaler() yields better overall
3. Cleaner Code: Eliminates intermediate variables by managing the full 
   workflow in a single object.
   ex. no cluttering with intermediate variables like X_train_imputed, X_train_scaled,
4. Simplified Deployment: Bundle preprocessing and modeling into one 
   exportable file for clean production scoring.
   ex. single serialized file (like a pickle file) containing the entire workflow


Feature / Behavior         No Pipeline                  Pipeline                        make_pipeline
----------------------------------------------------------------------------------------------------------------------
Step Naming                Manual variables             Explicitly user-defined         Automatically generated
Risk of Data Leakage       High                         Zero                            Zero
GridSearch Preprocessing   Impossible                   Easy (uses custom names)        Easy (uses lowercase class names)
Syntax Verbosity           High                         Medium (requires tuples)        Low

===============================================================================
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Loading Dataset & Simulating Production Conditions")

    # Load the Breast Cancer Wisconsin dataset (Binary Classification)
    cancer = load_breast_cancer()
    X = cancer.data
    y = cancer.target  # 0: Malignant, 1: Benign

    # Inject artificial missing values (NaNs) to test our imputer stage
    np.random.seed(42)
    mask = np.random.rand(*X.shape) < 0.05  # Inject 5% NaNs
    X_corrupted = X.copy()
    X_corrupted[mask] = np.nan

    # Split dataset into 80% Train and 20% Test
    X_train, X_test, y_train, y_test = train_test_split(
        X_corrupted, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"Dataset Loaded : {cancer.feature_names.shape[0]} features, {X.shape[0]} samples")
    print(f"Train Shape    : {X_train.shape} (with ~5% artificial missing NaNs)")
    print(f"Test Shape     : {X_test.shape}")

    # =========================================================================
    # STEP 2: Building Pipelines (Explicit vs. Shorthand)
    # =========================================================================
    print_section("2. Constructing Pipelines: Pipeline vs make_pipeline")

    # APPROACH A: Explicit `Pipeline` (Recommended for complex production graphs)
    # Accepts a list of (name, estimator) tuples.
    # ADVANTAGE: Allows explicit step naming for hyperparameter tuning (e.g., 'classifier__C').
    explicit_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=42, max_iter=1000)),
        ]
    )

    # APPROACH B: Shorthand `make_pipeline` (Recommended for quick scripting)
    # Automatically names steps using lowercase class names ('simpleimputer', 'standardscaler', etc.).
    shorthand_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(random_state=42, max_iter=1000),
    )

    print("\n[Explicit Pipeline Architecture]")
    print(explicit_pipeline)

    print("\n[Shorthand Pipeline Steps Automatically Generated]")
    for step_name, step_obj in shorthand_pipeline.named_steps.items():
        print(f"   - Step '{step_name}': {step_obj.__class__.__name__}")


    # =========================================================================
    # STEP 3: Why Pipelines Natively Eliminate Data Leakage
    # =========================================================================
    print_section("3. Cross-Validation & Data Leakage Prevention")

    # CONCEPTUAL MECHANICS OF LEAKAGE IN CROSS-VALIDATION:
    # WRONG WAY (Manual Preprocessing):
    # If you scale or impute the ENTIRE dataset before running K-Fold Cross-Validation:
    # 1. The scaler computes mean (μ) and variance (σ) across all rows.
    # 2. When K-Fold splits into K validation folds, the validation fold's information
    #    has ALREADY impacted the training fold's preprocessing parameters.
    # 3. Result: Artificial performance boost in CV, leading to model failure in production!
    #
    # RIGHT WAY (Scikit-Learn Pipeline Container):
    # When you pass a `Pipeline` object to `cross_val_score()`:
    # 1. For Fold k, the pipeline executes `fit_transform()` ONLY on the k-1 training folds.
    # 2. It calculates μ_train and σ_train strictly within that fold.
    # 3. It executes ONLY `.transform()` on the validation fold using fold-train parameters!
    # 4. Data leakage is mathematically impossible across cross-validation folds.

    cv_scores = cross_val_score(
        explicit_pipeline, X_train, y_train, cv=5, scoring="accuracy"
    )

    print(f"5-Fold Cross-Validation Accuracy Scores: {cv_scores.round(4)}")
    print(f"Mean CV Accuracy: {cv_scores.mean() * 100:.2f}% (± {cv_scores.std() * 100:.2f}%)")


    # =========================================================================
    # STEP 4: Fitting the End-to-End Execution Graph
    # =========================================================================
    print_section("4. Training & Evaluating on Unseen Holdout Test Data")

    # Calling pipeline.fit(X_train, y_train):
    # 1. Calls imputer.fit_transform(X_train)
    # 2. Passes result to scaler.fit_transform()
    # 3. Passes scaled result to classifier.fit(X_train_scaled, y_train)
    explicit_pipeline.fit(X_train, y_train)

    # Calling pipeline.predict(X_test):
    # 1. Calls imputer.transform(X_test) [No re-fitting!]
    # 2. Calls scaler.transform(X_test)  [No re-fitting!]
    # 3. Calls classifier.predict(X_test_scaled)
    y_pred = explicit_pipeline.predict(X_test)

    test_accuracy = accuracy_score(y_test, y_pred)
    print(f"\nHoldout Test Set Accuracy: {test_accuracy * 100:.2f}%\n")
    

    print("[Full Classification Report]")
    # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
    # Build a text report showing the main classification metrics.
    print(
        classification_report(
            y_test, y_pred, target_names=cancer.target_names
        )
    )

    print("=" * 75)
    print("  SUMMARY: WHY PIPELINES ARE THE PRODUCTION STANDARD")
    print("=" * 75)
    print("  1. Encapsulation: Combines cleaning, scaling, and modelling into a single object.")
    print("  2. Reproducibility: A single .fit() and .predict() manages the entire flow.")
    print("  3. Leakage Control: Guaranteed isolation of validation/test data in CV.")
    print("  4. Deployment Ready: Save the pipeline as a single file (e.g., joblib/pickle).")
    print("=" * 75)


if __name__ == "__main__":
    main()

"""
===========================================================================
  1. LOADING DATASET & SIMULATING PRODUCTION CONDITIONS
===========================================================================
Dataset Loaded : 30 features, 569 samples
Train Shape    : (455, 30) (with ~5% artificial missing NaNs)
Test Shape     : (114, 30)

===========================================================================
  2. CONSTRUCTING PIPELINES: PIPELINE VS MAKE_PIPELINE
===========================================================================

[Explicit Pipeline Architecture]
Pipeline(steps=[('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler()),
                ('classifier',
                 LogisticRegression(max_iter=1000, random_state=42))])

[Shorthand Pipeline Steps Automatically Generated]
   - Step 'simpleimputer': SimpleImputer
   - Step 'standardscaler': StandardScaler
   - Step 'logisticregression': LogisticRegression

===========================================================================
  3. CROSS-VALIDATION & DATA LEAKAGE PREVENTION
===========================================================================
5-Fold Cross-Validation Accuracy Scores: [0.978  0.967  0.967  0.9451 0.967 ]
Mean CV Accuracy: 96.48% (± 1.07%)

===========================================================================
  4. TRAINING & EVALUATING ON UNSEEN HOLDOUT TEST DATA
===========================================================================

Holdout Test Set Accuracy: 97.37%

[Full Classification Report]
              precision    recall  f1-score   support

   malignant       0.98      0.95      0.96        42 
      benign       0.97      0.99      0.98        72 

    accuracy                           0.97       114
   macro avg       0.97      0.97      0.97       114
weighted avg       0.97      0.97      0.97       114


precision ==> When the model predicts a specific class, how often is it right(%)? ex. 0.98 ===> 98.0% right
recall  ==> Out of all actual true cases of a class, how many did the model catch?
support ==> total count of actual samples for each class
f1-score ==> The balance (harmonic mean) between Precision and Recall. It gives a single combined score that penalizes extreme imbalance between the two.
macro avg  ==>  Treats both classes equally, ignoring class sizes
weighted avg ==>  Gives more weight to larger classes
===========================================================================
  SUMMARY: WHY PIPELINES ARE THE PRODUCTION STANDARD
===========================================================================
  1. Encapsulation: Combines cleaning, scaling, and modelling into a single object.
  2. Reproducibility: A single .fit() and .predict() manages the entire flow.
  3. Leakage Control: Guaranteed isolation of validation/test data in CV.
  4. Deployment Ready: Save the pipeline as a single file (e.g., joblib/pickle).
===========================================================================
"""    
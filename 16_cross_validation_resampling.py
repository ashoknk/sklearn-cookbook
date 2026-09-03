"""
===============================================================================
Robust Resampling & Advanced Cross-Validation (KFold vs StratifiedKFold)
===============================================================================
This script demonstrates:
1. Generating an imbalanced classification dataset to test fold resilience.
2. Standard KFold vs. StratifiedKFold: Comparing target class distributions per fold.
3. Rapid single-metric evaluation using `cross_val_score`.
4. Comprehensive multi-metric evaluation using `cross_validate` (tracking train/test scores and timing).
5. In-depth code comments explaining fold variance and distribution drift prevention.
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    cross_validate,
)

from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Generating Imbalanced Classification Dataset")

    # -------------------------------------------------------------------------
    # DATASET MECHANICS:
    # - n_samples = 500, weights=[0.85, 0.15]: Generates ~85% Class 0 and ~15% Class 1.
    # - Imbalanced datasets highlight the critical distinction between KFold and StratifiedKFold.
    # -------------------------------------------------------------------------
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        weights=[0.85, 0.15],
        random_state=42,
    )

    print(f"Total Samples    : {len(y)}")
    print(f"Class Distribution: {dict(pd.Series(y).value_counts())}")
    print(f"  Class 0 (Majority) : {(y == 0).sum()} samples ({(y == 0).mean() * 100:.1f}%)")
    print(f"  Class 1 (Minority) : {(y == 1).sum()} samples ({(y == 1).mean() * 100:.1f}%)")
    

    # =========================================================================
    # STEP 2: Comparing Fold Distribution Mechanics (KFold vs StratifiedKFold)
    # =========================================================================
    print_section("2. Fold Mechanics: KFold vs. StratifiedKFold")

    # 1. KFold (Standard Unconstrained Splitting):
    #    - Randomly splits data into K equal partitions without looking at target y.
    #    - PROBLEM: In imbalanced datasets, individual folds can suffer severe "distribution drift".
    #      A fold might randomly receive 5% positive cases, while another receives 25%,
    #      causing high metric variance across folds.
    #
    # 2. StratifiedKFold (Class-Balanced Resampling):
    #    - Enforces that EVERY fold contains approximately the same percentage of targeted classes
    #      as the complete dataset (~15% Class 1 in every single fold).
    #    - Protects minority classes from "test fold starvation" and stabilizes metric estimates.

    n_splits = 5
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    print("\n[Fold-by-Fold Minority Class (Class 1) Count Comparison]")
    print(f"{'Fold Number':<12} | {'Standard KFold (Class 1 Count)':<30} | {'StratifiedKFold (Class 1 Count)':<30}")
    print("-" * 75)

    for i, ((_, test_idx_kf), (_, test_idx_skf)) in enumerate(
        zip(kf.split(X, y), skf.split(X, y)), 1
    ):
        kf_class1_cnt = (y[test_idx_kf] == 1).sum()
        skf_class1_cnt = (y[test_idx_skf] == 1).sum()
        # print("test_idx_kf",len(test_idx_kf)) NOTE Testing
        # print("test_idx_kf",len(test_idx_skf)) NOTE Testing

        kf_pct = (kf_class1_cnt / len(test_idx_kf)) * 100
        skf_pct = (skf_class1_cnt / len(test_idx_skf)) * 100

        print(
            f"Fold {i:<7} | {kf_class1_cnt:2d} samples ({kf_pct:5.1f}%) {' ' * 10} | {skf_class1_cnt:2d} samples ({skf_pct:5.1f}%)"
        )
    

    # =========================================================================
    # STEP 3: Dynamic Evaluation via cross_val_score
    # =========================================================================
    print_section("3. Rapid Evaluation via cross_val_score")

    # `cross_val_score`:
    # - Convenience function to run CV evaluation for a SINGLE metric.
    # - Note: For classification tasks, passing `cv=5` automatically uses StratifiedKFold internally!
    # - Here we explicitly pass our `skf` object to demonstrate control.
    #  Do not need to call fit or predict manually because cross_val_score manages the complete training, testing, & scoring lifecycle for every fold.


    # Create a pipeline to scale data INSIDE each fold (prevents data leakage)
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))

    scores = cross_val_score(
        pipeline, X, y, cv=skf, scoring="roc_auc", n_jobs=-1
    )

    # 4. ROC-AUC (Receiver Operating Characteristic - Area Under Curve)
    #    - Evaluates model capability across ALL possible probability thresholds (0.0 to 1.0).
    #    - Measures the probability that the model ranks a randomly chosen positive sample
    #      higher than a randomly chosen negative sample.
    #     - Scale: 0.5 = Random guessing, 1.0 = Perfect ranking discrimination.
    # Instead of evaluating a single hard cutoff (like 50%), ROC-AUC checks how well
    # the model ranks probabilities across EVERY possible cutoff from 0.0 to 1.0.
    
    # Higher ROC-AUC means better separation (ranking accuracy), not higher values.
    # The model successfully assigns higher probabilities to true Class 1 items than it does to Class 0 items. 
    # It clearly distinguishes between the two groups.  

    print(f"5-Fold ROC-AUC Scores: {scores.round(4)}")
    print(f"Mean ROC-AUC          : {scores.mean():.4f} (± {scores.std():.4f})")
    

    # =========================================================================
    # STEP 4: Advanced Multi-Metric Evaluation via cross_validate
    # =========================================================================
    print_section("4. Advanced Multi-Metric Evaluation via cross_validate")

    # `cross_validate`:
    # - Evaluates MULTIPLE metrics simultaneously in a single execution pass.
    # - Returns fit/score execution times (`fit_time`, `score_time`).
    # - Can return training fold performance (`return_train_score=True`) to diagnose overfitting!

    scoring_metrics = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "roc_auc": "roc_auc",
    }

    cv_results = cross_validate(
        pipeline,
        X,
        y,
        cv=skf,
        scoring=scoring_metrics,
        return_train_score=True,
        n_jobs=-1,
    )

    # Format results dictionary into a summary DataFrame
    summary_metrics = []
    for metric_name in scoring_metrics.keys():
        train_mean = cv_results[f"train_{metric_name}"].mean()
        test_mean = cv_results[f"test_{metric_name}"].mean()
        test_std = cv_results[f"test_{metric_name}"].std()

        summary_metrics.append(
            {
                "Evaluation Metric": metric_name.upper(),
                "Mean Train Score": f"{train_mean:.4f}",
                "Mean Test Score": f"{test_mean:.4f}",
                "Test Std Dev (±)": f"{test_std:.4f}",
            }
        )

    summary_df = pd.DataFrame(summary_metrics)
    print("\n[Multi-Metric Cross-Validation Summary Table]")
    print(summary_df.to_string(index=False))

    print("\n[Execution Timing Metrics]")
    print(f"  Total Fit Time Across Folds   : {cv_results['fit_time'].sum():.4f} seconds")
    print(f"  Total Score Time Across Folds : {cv_results['score_time'].sum():.4f} seconds")

    """
    Total Fit Time Across Folds: 
        The cumulative time (in seconds) the computer spent training the model across all cross-validation folds.
    Total Score Time Across Folds: 
        The cumulative time (in seconds) the computer spent evaluating/predicting using the trained model on the test splits across all folds.
    When a machine learning model works, it goes through two distinct stages: Learning and Testing.

    Fit Time is 'Study Time': 
        This is how long the algorithm spent analyzing the training data to learn patterns.
    Score Time is 'Exam Time': 
        This is how long the algorithm took to make predictions on unseen data and calculate its final test score."""

    print("\n" + "=" * 75)
    print("  SUMMARY FOR PRODUCTION CROSS-VALIDATION")
    print("=" * 75)
    print("  1. Always use StratifiedKFold for classification tasks to guarantee class balance.")
    print("  2. Use `cross_val_score` for fast single-metric checks during baseline testing.")
    print("  3. Use `cross_validate` for multi-metric reports and overfitting checks (`return_train_score=True`).")
    print("  4. Always pass a Pipeline to CV functions to prevent data leakage across folds!")
    print("=" * 75)


if __name__ == "__main__":
    main()

"""
===========================================================================
  1. GENERATING IMBALANCED CLASSIFICATION DATASET
===========================================================================
Total Samples    : 500
Class Distribution: {0: 422, 1: 78}
  Class 0 (Majority) : 422 samples (84.4%)
  Class 1 (Minority) : 78 samples (15.6%)

===========================================================================
  2. FOLD MECHANICS: KFOLD VS. STRATIFIEDKFOLD
===========================================================================

[Fold-by-Fold Minority Class (Class 1) Count Comparison]
Fold Number  | Standard KFold (Class 1 Count)         | StratifiedKFold (Class 1 Count)        
---------------------------------------------------------------------------
Fold 1       | 18 samples ( 18.0%)                    | 16 samples ( 16.0%)
Fold 2       | 12 samples ( 12.0%)                    | 16 samples ( 16.0%)
Fold 3       | 19 samples ( 19.0%)                    | 16 samples ( 16.0%)
Fold 4       | 17 samples ( 17.0%)                    | 15 samples ( 15.0%)
Fold 5       | 12 samples ( 12.0%)                    | 15 samples ( 15.0%)

===========================================================================
  3. RAPID EVALUATION VIA CROSS_VAL_SCORE
===========================================================================
5-Fold ROC-AUC Scores: [0.9531 0.9635 0.9419 0.9575 0.9702]
Mean ROC-AUC          : 0.9573 (± 0.0096)

===========================================================================
  4. ADVANCED MULTI-METRIC EVALUATION VIA CROSS_VALIDATE
===========================================================================

[Multi-Metric Cross-Validation Summary Table]
Evaluation Metric Mean Train Score Mean Test Score Test Std Dev (±)
         ACCURACY           0.9230          0.9220           0.0117
        PRECISION           0.8256          0.8207           0.0614
           RECALL           0.6442          0.6417           0.0461
          ROC_AUC           0.9610          0.9573           0.0096

[Execution Timing Metrics]
  Total Fit Time Across Folds   : 0.0125 seconds
  Total Score Time Across Folds : 0.0089 seconds

===========================================================================
  SUMMARY FOR PRODUCTION CROSS-VALIDATION
===========================================================================
  1. Always use StratifiedKFold for classification tasks to guarantee class balance.
  2. Use `cross_val_score` for fast single-metric checks during baseline testing.
  3. Use `cross_validate` for multi-metric reports and overfitting checks (`return_train_score=True`).
  4. Always pass a Pipeline to CV functions to prevent data leakage across folds!
===========================================================================
"""    
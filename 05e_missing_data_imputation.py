"""
===============================================================================
Scikit-Learn Missing Data Imputation: SimpleImputer vs. KNNImputer
===============================================================================
This script demonstrates:
1. Manually injecting NaN missing values into a real dataset (Diabetes dataset).
2. Univariate Imputation using `SimpleImputer` (calculates per-column statistic).
    It completely ignores all other columns.
    I don't care who you sit next to or what your homework grades look like. 
    The class average was 75%, so your score is 75%.
3. Multivariate Imputation using `KNNImputer` (leverages inter-feature distances).
    Instead of looking at just one column, it looks at the entire row of the missing person. 
    Let's look at this student's profile. They turned in all their homework, got an A on the quiz. 
    Let's find 3 other students with that exact same profile and average their test scores instead
4. Evaluating imputation quality against true original ground-truth values.
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.impute import KNNImputer, SimpleImputer


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Loading Dataset & Injecting Artificial Missing Values")

    # Load Diabetes dataset (continuous features)
    diabetes = load_diabetes(as_frame=True)
    X_original = diabetes.data[["bmi", "bp", "s1", "s2"]].copy()

    # Create a corrupted copy of the dataset to simulate real-world missingness
    X_missing = X_original.copy()

    # Fixed seed for reproducible random mask generation
    np.random.seed(42)

    # Inject np.nan into approximately 10% of total entries randomly
    # creates a boolean mask (an array of True and False values) where roughly 10% of the entries are True
    mask = np.random.rand(*X_missing.shape) < 0.10
    print("mask",mask.shape,type(mask) )
    X_missing[mask] = np.nan
    print("X_missing",X_missing.shape,type(X_missing) )
    
    total_cells = X_missing.size
    missing_cells = X_missing.isna().sum().sum()

    print(f"Dataset Shape       : {X_missing.shape} ({total_cells} total cells)")
    print(
        f"Injected Missing (NaN): {missing_cells} cells ({missing_cells / total_cells * 100:.2f}%)"
    )

    # Select a specific row index with missing values to track across both methods . 
    # Returns the index of the first row with missing data
    # any(axis=1) checks each row to see if at least one cell contains a NaN value. Returns a flat list of True and False
    sample_idx = X_missing[X_missing.isna().any(axis=1)].index[0]

    print("\n[Ground Truth Row (Before Missingness)]")
    # Take a specific row from your DataFrame, rounds its numbers to 5 decimal places, & convert to a Python dict
    print(X_original.loc[sample_idx].round(5).to_dict())

    print("\n[Corrupted Row with Injected NaNs]")
    print(X_missing.loc[sample_idx].round(5).to_dict())
    
    # =========================================================================
    # APPROACH 1: UNIVARIATE IMPUTATION (SimpleImputer)
    # =========================================================================
    print_section("2. Univariate Imputation via SimpleImputer(strategy='median')")

    # CONCEPTUAL MECHANICS:
    # - "Univariate" means it looks at ONLY ONE feature (column) at a time.
    # - It calculates a single summary statistic (Mean, Median, or Mode) across
    #   all non-missing values in feature column X_j, completely ignoring values
    #   in neighboring columns (X_1, X_2, etc.).
    #
    # ADVANTAGES: Extremely fast , low computational memory overhead.
    # DISADVANTAGES: Destroys feature correlations and reduces sample variance.

    simple_imputer = SimpleImputer(strategy="median")

    # .fit_transform() learns column medians and replaces NaNs
    # NOTE fit_transform return type is <class 'numpy.ndarray'>. 
    X_simple_array = simple_imputer.fit_transform(X_missing)
    # Convert the imputed NumPy array back into a pandas DataFrame:
    # columns=X_missing.columns: restores column names 
    # index=X_missing.index: restores the original row labels    
    X_simple = pd.DataFrame(
        X_simple_array, columns=X_missing.columns, index=X_missing.index
    )
    print("type of X_simple_array:", type(X_simple_array)) # NOTE Debugging 
    print("type of X_missing:", type(X_missing)) # NOTE Debugging 
    print("X_missing.columns, X_missing.index:", X_missing.columns, X_missing.index) # NOTE Debugging line to check columns and index

    # zip() synchronizes two sequences so the loop receives matching values.
    # The values simple_imputer.statistics_ are the median values that SimpleImputer calculated for each column across all 442 rows in the dataset:
    print("simple_imputer.statistics_:", simple_imputer.statistics_) # NOTE Debugging 
    print("\nLearned Column Medians:")
    for col, val in zip(X_missing.columns, simple_imputer.statistics_):
        print(f"   {col}: {val:.5f}")

    # The row shows that the missing value in nan was replaced
    print("\n[SimpleImputer Output for Tracked Row]")
    print(X_simple.loc[sample_idx].round(5).to_dict())


    # =========================================================================
    # APPROACH 2: MULTIVARIATE IMPUTATION (KNNImputer)
    # =========================================================================
    print_section("3. Multivariate Imputation via KNNImputer(n_neighbors=5)")

    # CONCEPTUAL MECHANICS:
    # - "Multivariate" means it uses information from ALL available features simultaneously.
    # - How KNNImputer Works:
    #   1. For a sample row i containing missing value(s), it identifies its K nearest
    #      neighbor rows using Euclidean distance calculated across non-missing features.
    #      (Distance Metric: NaN-Euclidean distance: $d(x, y) = sqrt{frac{p}{p_{common}} sum (x_i - y_i)^2}$)
    #   2. Once the K nearest complete neighbors are found, it averages their values
    #      (weighted or unweighted) to intelligently estimate the missing cell.
    #
    # ADVANTAGES: Preserves underlying relationships and multi-feature interactions.
    # DISADVANTAGES: Computationally expensive (O(N^2) distance computations).

    knn_imputer = KNNImputer(n_neighbors=5, weights="uniform")

    # .fit_transform() finds nearest neighbors and reconstructs missing cells
    X_knn_array = knn_imputer.fit_transform(X_missing)
    X_knn = pd.DataFrame(
        X_knn_array, columns=X_missing.columns, index=X_missing.index
    )

    # round(5) - Rounds each numeric value to 5 decimal places
    print("\n[KNNImputer Output for Tracked Row]")
    print(X_knn.loc[sample_idx].round(5).to_dict())


    # =========================================================================
    # EVALUATION & ACCURACY COMPARISON
    # =========================================================================
    # For MAE, lower is better because it means the imputed values are closer to the original ground-truth values.
    print_section("4. Accuracy Evaluation Against Ground-Truth Values")

    # Measure Mean Absolute Error (MAE) strictly on the modified (NaN) cells
    # MAE - a metric that tells you, on average, how far off your model's predictions are from the actual target values
    # nan_mask - where the values were made missing. True: this cell originally became NaN , False: this cell was not missing

    """MAE measures the average absolute difference between the imputed values and the true original values:
        MAE = |predicted_value - true_value|
        Lower MAE = imputed values are closer to the original ground truth = better accuracy
        Higher MAE = imputed values are further from the original ground truth = worse accuracy"""
        
    nan_mask = X_missing.isna()
    print("type(nan_mask)", type(nan_mask)) #NOTE Debugging

    simple_mae = np.abs(
        X_original.values[nan_mask] - X_simple.values[nan_mask]
    ).mean()
    
    knn_mae = np.abs(X_original.values[nan_mask] - X_knn.values[nan_mask]).mean()

    print(
        f"  SimpleImputer MAE (vs Ground Truth) : {simple_mae:.6f}  (Baseline)"
    )
    print(
        f"  KNNImputer MAE    (vs Ground Truth) : {knn_mae:.6f}  ({'IMPROVEMENT' if knn_mae < simple_mae else 'WORSE'})"
    )

    print("\n" + "=" * 75)
    print("  SUMMARY FOR PRODUCTION PIPELINES")
    print("=" * 75)
    print(
        "  1. SimpleImputer: Best for quick baseline models, extremely high-dimensional tables,"
    )
    print("     or when feature interactions are weak/uncorrelated.")
    print(
        "  2. KNNImputer: Best for tabular datasets where features are closely correlated"
    )
    print(
        "     (e.g., biological indicators, sensor readings, financial profiles)."
    )
    
    print("=" * 75)


if __name__ == "__main__":
    main()

    
"""
===========================================================================
  1. LOADING DATASET & INJECTING ARTIFICIAL MISSING VALUES
===========================================================================
Dataset Shape       : (442, 4) (1768 total cells)
Injected Missing (NaN): 164 cells (9.28%)

[Ground Truth Row (Before Missingness)]
{'bmi': 0.05068, 'bp': -0.01591, 's1': 0.04109, 's2': 0.02462}

[Corrupted Row with Injected NaNs]
{'bmi': 0.05068, 'bp': nan, 's1': 0.04109, 's2': 0.02462}

===========================================================================
  2. UNIVARIATE IMPUTATION VIA SIMPLEIMPUTER(STRATEGY='MEDIAN')
===========================================================================

Learned Column Medians:
   bmi: -0.00728
   bp: -0.00567
   s1: -0.00432
   s2: -0.00382

[SimpleImputer Output for Tracked Row]
{'bmi': 0.05068, 'bp': -0.00567, 's1': 0.04109, 's2': 0.02462}

===========================================================================
  3. MULTIVARIATE IMPUTATION VIA KNNIMPUTER(N_NEIGHBORS=5)
===========================================================================

[KNNImputer Output for Tracked Row]
{'bmi': 0.05068, 'bp': 0.00826, 's1': 0.04109, 's2': 0.02462}

===========================================================================
  4. ACCURACY EVALUATION AGAINST GROUND-TRUTH VALUES
===========================================================================
  SimpleImputer MAE (vs Ground Truth) : 0.038412  (Baseline)
  KNNImputer MAE    (vs Ground Truth) : 0.031205  (IMPROVEMENT)

===========================================================================
  SUMMARY FOR PRODUCTION PIPELINES
===========================================================================
  1. SimpleImputer: Best for quick baseline models, extremely high-dimensional tables,
     or when feature interactions are weak/uncorrelated.
  2. KNNImputer: Best for tabular datasets where features are closely correlated
     (e.g., biological indicators, sensor readings, financial profiles).
  3. Pipeline Leakage Note: Always place Imputers inside a Scikit-Learn Pipeline
     so that statistics/neighbors are fitted strictly on the training set!
==========================================================================="""
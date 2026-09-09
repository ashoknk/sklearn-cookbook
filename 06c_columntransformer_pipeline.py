"""
===============================================================================
Scikit-Learn Workflow Automation: ColumnTransformer Mechanics
===============================================================================
This script demonstrates:
1. Creating a heterogeneous dataset (numeric and categorical columns).
2. Building individual preprocessing sub-pipelines for each feature type.
   Use a Pipeline when you want to chain your data cleaning step (the ColumnTransformer) directly to a Machine Learning model
3. Combining operations into a single, automated ColumnTransformer graph.
4. Dynamically targeting columns by data type using `make_column_selector`.
===============================================================================


Key Differences: File 06A vs File 06B
===============================================================================
In 06A, we performed basic single-step imputation directly inside the
ColumnTransformer

In 06B, we take a step further by chaining multiple steps together using 
sklearn Pipelines. Numeric data is now imputed and scaled, while 
categorical data is imputed and one-hot encoded. We also dynamic-extract 
feature names using get_feature_names_out() instead of manually recreating columns
===============================================================================

"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Creating Heterogeneous Dataset with Mixed Data Types")

    # -------------------------------------------------------------------------
    # Create a synthetic dataset simulating real-world tabular data:
    # - Numeric features (age, income): varied scales + missing values (NaN).
    # - Categorical features (city, membership): nominal strings.
    # -------------------------------------------------------------------------
    raw_data = pd.DataFrame(
        {
            "age": [25.0, 48.0, np.nan, 33.0, 52.0],  # Continuous (needs Impute + Scale)
            "income": [50000.0, np.nan, 120000.0, 65000.0, 95000.0],  # Continuous (needs Impute + Scale)
            "city": ["New York", "Paris", "Tokyo", "Paris", np.nan],  # Nominal (needs Impute + OHE)
            "membership": ["Gold", "Silver", "Silver", "Bronze", "Gold"],  # Categorical
        }
    )

    print("\n[Raw Input DataFrame]")
    print(raw_data)
    print("\n[DataFrame Data Types]")
    print(raw_data.dtypes)
    

    # =========================================================================
    # STEP 2: Build Modular Preprocessing Sub-Pipelines
    # =========================================================================
    print_section("2. Defining Feature-Specific Preprocessing Sub-Pipelines")

    # CONCEPTUAL MECHANICS:
    # A single column often requires sequential steps (e.g., Impute NaNs -> Scale).
    # We wrap sequential operations into a Scikit-Learn `Pipeline` before passing
    # them to the ColumnTransformer.

    # 1. Pipeline for Continuous/Numeric Features:
    #    Step 1: Fill missing values with median
    #    Step 2: Standardize values to Mean=0, Variance=1
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # 2. Pipeline for Categorical Features:
    #    Step 1: Fill missing values with 'missing' indicator string
    #    Step 2: Apply One-Hot Encoding (handle unseen classes safely)
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
        ]
    )

    print("✓ Numeric Sub-Pipeline Initialized    : SimpleImputer(median) -> StandardScaler")
    print("✓ Categorical Sub-Pipeline Initialized: SimpleImputer(constant) -> OneHotEncoder")
    

    # =========================================================================
    # STEP 3: Assemble ColumnTransformer using Dynamic Type Selectors
    # =========================================================================
    print_section("3. Binding Transformations via ColumnTransformer & Selectors")

    # CONCEPTUAL MECHANICS OF ColumnTransformer:
    # ColumnTransformer applies transformations in parallel across specified column subsets
    # and horizontally concatenates (np.hstack) the resulting feature matrices.
    #
    # WHY USE `make_column_selector`?
    # Instead of hardcoding column names (e.g., ['age', 'income']), dynamic selectors
    # inspect column data types (dtypes) at runtime:
    # - selector(dtype_include=np.number) -> Grabs all float/int columns automatically.
    # - selector(dtype_include=object)   -> Grabs all string/object columns automatically.
    # This prevents code breakage when new columns are added to your database!

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_transformer,
                make_column_selector(dtype_include=np.number),
            ),
            (
                "cat",
                categorical_transformer,
                make_column_selector(dtype_include=object),
            ),
        ],
        remainder="drop",  # Drops any unselected columns (default behavior)
    )

    print("✓ ColumnTransformer Graph Configured.")

    # =========================================================================
    # STEP 4: Execute Transformation & Inspect Feature Output
    # =========================================================================
    print_section("4. Executing .fit_transform() Across Heterogeneous Matrix")

    # Fit all internal transformers on raw_data and transform in one automated pass
    processed_array = preprocessor.fit_transform(raw_data)

    # Retrieve auto-generated feature names from all transformers
    feature_names = preprocessor.get_feature_names_out()

    # Convert output back into a Pandas DataFrame for visualization
    processed_df = pd.DataFrame(processed_array, columns=feature_names)

    print("\n[Processed Output Matrix (Standardized & One-Hot Encoded)]")
    print(processed_df.round(2))

    print("\n" + "=" * 75)
    print("  SUMMARY: WHY COLUMNTRANSFORMER IS ESSENTIAL FOR CLEAN CODE")
    print("=" * 75)
    print("  1. Prevents Manual Loops: No messy Pandas .apply() or custom function loops.")
    print("  2. Eliminates Code Duplication: Declaratively targets dtypes in a single place.")
    print("  3. Production-Ready: The entire preprocessor object can be serialized (pickled)")
    print("     or nested directly inside a downstream estimator Pipeline!")
    print("=" * 75)


if __name__ == "__main__":
    main()

"""
===========================================================================
  1. CREATING HETEROGENEOUS DATASET WITH MIXED DATA TYPES
===========================================================================

[Raw Input DataFrame]
    age    income      city membership
0  25.0   50000.0  New York       Gold
1  48.0       NaN     Paris     Silver
2   NaN  120000.0     Tokyo     Silver
3  33.0   65000.0     Paris     Bronze
4  52.0   95000.0       NaN       Gold

[DataFrame Data Types]
age           float64
income        float64
city           object
membership     object
dtype: object

===========================================================================
  2. DEFINING FEATURE-SPECIFIC PREPROCESSING SUB-PIPELINES
===========================================================================
✓ Numeric Sub-Pipeline Initialized    : SimpleImputer(median) -> StandardScaler
✓ Categorical Sub-Pipeline Initialized: SimpleImputer(constant) -> OneHotEncoder

===========================================================================
  3. BINDING TRANSFORMATIONS VIA COLUMNTRANSFORMER & SELECTORS
===========================================================================
✓ ColumnTransformer Graph Configured.

===========================================================================
  4. EXECUTING .FIT_TRANSFORM() ACROSS HETEROGENEOUS MATRIX
===========================================================================

[Processed Output Matrix (Standardized & One-Hot Encoded)]
   num__age  num__income  cat__city_New York  cat__city_Paris  cat__city_Tokyo  cat__city_missing  cat__membership_Bronze  cat__membership_Gold  cat__membership_Silver
0    -1.288       -1.336                 1.0              0.0              0.0                0.0                     0.0                   1.0                     0.0
1     0.910        -0.58                 0.0              1.0              0.0                0.0                     0.0                   0.0                     1.0
2     0.222        1.802                 0.0              0.0              1.0                0.0                     0.0                   0.0                     1.0
3    -0.561       -0.697                 0.0              1.0              0.0                0.0                     1.0                   0.0                     0.0
4     1.258        0.711                 0.0              0.0              0.0                1.0                     0.0                   1.0                     0.0

===========================================================================
  SUMMARY: WHY COLUMNTRANSFORMER IS ESSENTIAL FOR CLEAN CODE
===========================================================================
  1. Prevents Manual Loops: No messy Pandas .apply() or custom function loops.
  2. Eliminates Code Duplication: Declaratively targets dtypes in a single place.
  3. Production-Ready: The entire preprocessor object can be serialized (pickled)
     or nested directly inside a downstream estimator Pipeline!
==========================================================================="""    
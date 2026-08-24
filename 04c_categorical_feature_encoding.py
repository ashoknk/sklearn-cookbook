"""
===============================================================================
Scikit-Learn Categorical Feature Encoding & Production Edge Cases
===============================================================================
This script demonstrates:
1. Encoding Ordinal Features using `OrdinalEncoder` with explicit category ranking.
2. Encoding Nominal Features using `OneHotEncoder` with sparse matrix conversion.
3. Handling Production Edge-Cases: Dealing with unseen categorical values in test/production data using `handle_unknown='ignore'`.

    OrdinalEncoder/OrdinalEncoder --> fit_transform()
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder


def main():
    print("=" * 75)
    print("  SCIKIT-LEARN CATEGORICAL ENCODING & PRODUCTION EDGE CASES")
    print("=" * 75)

    # -------------------------------------------------------------------------
    # STEP 1: Create a Synthetic Mock Dataset
    # -------------------------------------------------------------------------
    # - "education_level": An ORDINAL feature where order matters (High School < Bachelors < PhD).
    # - "city": A NOMINAL feature where order does NOT matter (New York, Paris, Tokyo).
    # -------------------------------------------------------------------------
    train_data = pd.DataFrame(
        {
            "education_level": ["Masters", "Bachelors", "High School", "PhD", "Bachelors", "Masters"],
            "city": ["New York", "Paris", "Tokyo", "Paris","Tokyo","New York"],
        }
    )

    print("\n[Original Training Dataset]")
    print(train_data)

    # =========================================================================
    # PART 1: ORDINAL ENCODING (For Ordered Categorical Features)
    # =========================================================================
    print("\n" + "-" * 75)
    print("  PART 1: ORDINAL ENCODING (education_level)")
    print("-" * 75)

    # CONCEPTUAL MECHANICS:
    # - OrdinalEncoder converts strings to integers while preserving hierarchical rank.
    # - IMPORTANT: By default, OrdinalEncoder ranks categories alphabetically!
    #   To enforce mathematical order (High School=0, Bachelors=1, PhD=2),
    #   we must explicitly pass the hierarchy via the `categories` parameter.

    education_hierarchy = [["High School", "Bachelors", "Masters", "PhD"]]

    ordinal_encoder = OrdinalEncoder(categories=education_hierarchy)

    # Fit and transform the training feature
    # (Note: Scikit-Learn encoders expect a 2D array/DataFrame input, e.g. train_data[['education_level']])
    train_data["education_encoded"] = ordinal_encoder.fit_transform(
        train_data[["education_level"]]
    )

    print("\n[Ordinal Encoding Applied]")
    print(train_data[["education_level", "education_encoded"]])
    print(f"\nLearned Ordinal Categories: {ordinal_encoder.categories_}")


    # =========================================================================
    # PART 2: ONE-HOT ENCODING (For Unordered/Nominal Features)
    # =========================================================================
    print("\n" + "-" * 75)
    print("  PART 2: ONE-HOT ENCODING (city)")
    print("-" * 75)

    # CONCEPTUAL MECHANICS:
    # - Nominal features have no rank. If we used integer encoding (0, 1, 2), algorithms
    #   like Logistic Regression or Linear Regression would incorrectly assume Paris (1)
    #   is "greater than" New York (0).
    # - OneHotEncoder creates a binary indicator column (0 or 1) for each unique category.
    # - `sparse_output=False`: Returns a standard dense NumPy array instead of a scipy sparse matrix
    #   (useful for small datasets or viewing in DataFrames).
    # - `handle_unknown='ignore'`: Crucial for production! If an unseen category appears during
    #   model inference, it sets all one-hot columns to 0 instead of throwing a ValueError.

    # https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html#sklearn.preprocessing.OneHotEncoder.get_feature_names_out
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

    # Fit and transform the nominal 'city' column
    ohe_train_array = ohe.fit_transform(train_data[["city"]])

    # Convert the resulting numpy array into a DataFrame using learned feature names
    ohe_feature_names = ohe.get_feature_names_out(["city"])
    train_ohe_df = pd.DataFrame(
        ohe_train_array,
        columns=ohe_feature_names,
        index=train_data["city"],  
    )

    print("\n[One-Hot Encoded Features (Train)]")
    print(train_ohe_df)
    print(f"\nLearned Nominal Categories: {ohe.categories_}")
    
    
    # =========================================================================
    # PART 3: PRODUCTION EDGE-CASE (Unseen Category Simulation)
    # =========================================================================
    print("\n" + "-" * 75)
    print("  PART 3: SIMULATING UNSEEN CATEGORY IN PRODUCTION ('London')")
    print("-" * 75)

    # CONCEPTUAL MECHANICS:
    # In real-world production, incoming user data might contain new, unseen values
    # (e.g., a new city like 'London') that were not present in the training set.
    # Without `handle_unknown='ignore'`, Scikit-Learn will raise:
    # `ValueError: Found unknown categories ['London'] in column 0 during transform`.

    production_test_data = pd.DataFrame(
        {
            "education_level": ["PhD", "Bachelors"],
            "city": [
                "London",
                "New York",
            ],  # 'London' is completely UNSEEN during fit()!
        }
    )

    print("\n[Incoming Production Test Batch]")
    print(production_test_data)

    # Apply ONLY .transform() on test data (never .fit_transform()!)
    prod_ordinal_encoded = ordinal_encoder.transform(
        production_test_data[["education_level"]]
    )
    prod_ohe_array = ohe.transform(production_test_data[["city"]])

    # Convert to DataFrame for visualization
    prod_ohe_df = pd.DataFrame(
    prod_ohe_array,
    columns=ohe_feature_names,
    index=production_test_data["city"], 
    )

    print("\n[Production Ordinal Output]")
    print(
        pd.DataFrame(
            prod_ordinal_encoded,
            columns=["education_encoded"],
            index=production_test_data.index,
        )
    )

    print("\n[Production One-Hot Output with handle_unknown='ignore']")
    print(prod_ohe_df)

    print("\n" + "=" * 75)
    print("  KEY TAKEAWAYS FOR PRODUCTION PIPELINES")
    print("=" * 75)
    print(
        "  1. OrdinalEncoder: Use for ordered categories. Explicitly pass `categories` list."
    )
    print(
        "  2. OneHotEncoder: Use for nominal categories to avoid imposing artificial rank."
    )
    print(
        "  3. Robust Pipelines: Always set `handle_unknown='ignore'` in OneHotEncoder to"
    )
    print(
        "     gracefully output all 0s when unseen categories arrive in real-time predictions."
    )
    print("=" * 75)


if __name__ == "__main__":
    main()


"""===========================================================================
  SCIKIT-LEARN CATEGORICAL ENCODING & PRODUCTION EDGE CASES
===========================================================================

[Original Training Dataset]
  education_level      city
0       Bachelors  New York
1     High School     Paris
2             PhD     Tokyo
3       Bachelors     Paris

---------------------------------------------------------------------------
  PART 1: ORDINAL ENCODING (education_level)
---------------------------------------------------------------------------

[Ordinal Encoding Applied]
  education_level  education_encoded
0       Bachelors                1.0
1     High School                0.0
2             PhD                2.0
3       Bachelors                1.0

Learned Ordinal Categories: [array(['High School', 'Bachelors', 'PhD'], dtype=object)]

---------------------------------------------------------------------------
  PART 2: ONE-HOT ENCODING (city)
---------------------------------------------------------------------------

[One-Hot Encoded Features (Train)]
   city_New York  city_Paris  city_Tokyo
0            1.0         0.0         0.0
1            0.0         1.0         0.0
2            0.0         0.0         1.0
3            0.0         1.0         0.0

Learned Nominal Categories: [array(['New York', 'Paris', 'Tokyo'], dtype=object)]

---------------------------------------------------------------------------
  PART 3: SIMULATING UNSEEN CATEGORY IN PRODUCTION ('London')
---------------------------------------------------------------------------

[Incoming Production Test Batch]
  education_level      city
0             PhD    London
1       Bachelors  New York

[Production Ordinal Output]
   education_encoded
0                2.0
1                1.0

[Production One-Hot Output with handle_unknown='ignore']
   city_New York  city_Paris  city_Tokyo
0            0.0         0.0         0.0
1            1.0         0.0         0.0

===========================================================================
  KEY TAKEAWAYS FOR PRODUCTION PIPELINES
===========================================================================
  1. OrdinalEncoder: Use for ordered categories. Explicitly pass `categories` list.
  2. OneHotEncoder: Use for nominal categories to avoid imposing artificial rank.
  3. Robust Pipelines: Always set `handle_unknown='ignore'` in OneHotEncoder to
     gracefully output all 0s when unseen categories arrive in real-time predictions.
==========================================================================="""    
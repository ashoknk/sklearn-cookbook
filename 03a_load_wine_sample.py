"""
===============================================================================
Scikit-Learn Dataset Inspection: load_wine()
===============================================================================
This script demonstrates:
1. Loading the Wine dataset into a Pandas DataFrame (`as_frame=True`).
2. Printing all 13 chemical feature names.
3. Displaying the first 10 data samples along with their target wine class names.
===============================================================================
"""

import pandas as pd
from sklearn.datasets import load_wine


def main():
    print("=" * 75)
    print("  SCIKIT-LEARN WINE DATASET INSPECTION")
    print("=" * 75)

    # 1. Load the wine dataset directly as a Pandas DataFrame
    # https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html
    wine = load_wine(as_frame=True)

    # Extract features (X) and targets (y)
    df = wine.frame  # Contains features + target column
    feature_names = wine.feature_names
    target_names = wine.target_names  # ['class_0', 'class_1', 'class_2']
    # 2. Add text labels for the wine species/class
    df["class_name"] = wine.target.map(lambda x: wine.target_names[x])
    print(f"\n[Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns]")



    # 2. Display Feature Names
    print(f"\n[Total Features: {len(feature_names)}]")
    print("-" * 75)
    for i, name in enumerate(feature_names, 1):
        print(f"  Feature {i:2d}: {name}")

    
    # 3. Display First 5 Samples
    print("\n[First 5 Data Samples]")
    print("-" * 75)

    # Configure Pandas display settings so all columns print cleanly in the terminal
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    # Display the first 5 rows
    print(df.head(5).to_string(index=True))


    # 4. Display Class Counts
    print("\n[Wine Target Classes Distribution]")
    print("-" * 75)
    for idx, class_name in enumerate(target_names):
        count = (wine.target == idx).sum()
        print(f"  Class {idx} ({class_name}): {count} samples")

    # 3. Select 5 samples focusing ONLY on 'alcohol', 'malic_acid', and 'class_name'
    focused_samples = df[["alcohol", "malic_acid", "class_name"]].head(5)

    print("\n[5 Samples Focused on 'alcohol' & 'malic_acid']")
    print("-" * 55)
    print(focused_samples.to_string(index=True))

    

if __name__ == "__main__":
    main()
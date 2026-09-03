"""
===============================================================================
Unsupervised Structural Space Compression: Principal Component Analysis (PCA)
===============================================================================
This script demonstrates:
1. Loading the high-dimensional Digits dataset (64 pixel dimensions).
2. Applying Principal Component Analysis (PCA) to compress feature space.
3. Analyzing `explained_variance_ratio_` and cumulative variance retention.
4. Measuring downstream training acceleration and performance impact.
5. In-depth comments explaining covariance matrices, eigenvectors, and orthogonality.
===============================================================================
"""

import time
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Loading High-Dimensional Digits Dataset (8x8 Images)")

    # Load 8x8 pixel handwritten digit dataset (64 features per sample)
    digits = load_digits()
    X = digits.data  # 64 continuous pixel intensity values (0 to 16)
    y = digits.target  # Digits 0 through 9

    # Split into 80% Train and 20% Test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # CRITICAL REQUIREMENT FOR PCA: FEATURE SCALING / MEAN CENTERING!
    # PCA maximizes variance along orthogonal axes. If features have different scales,
    # large-scale features will artificially dominate the principal components regardless
    # of their true structural importance!
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Dataset Dimensions : {X.shape[0]} samples, {X.shape[1]} original features (pixels)")
    print(f"Train / Test Split : {X_train.shape[0]} train / {X_test.shape[0]} test samples")
    

    # =========================================================================
    # STEP 2: Mathematical Mechanics of PCA
    # =========================================================================
    print_section("2. Mathematical Mechanics of PCA Space Compression")

    """
    HOW PRINCIPAL COMPONENT ANALYSIS (PCA) WORKS:

    1. What PCA Tries to Do:
    - PCA simplifies your data by creating a new set of independent, non-overlapping directions called Principal Components.
    - The First Component (PC1) is a straight line drawn through the data that captures 
        the widest possible spread (variance) of your information.
    - The Second Component (PC2) is drawn at a strict 90-degree angle to the first line, 
        capturing the next largest amount of remaining spread, and so on.

    2. How it Works Step-by-Step:
    a. Calculates how all features relate to each other in your dataset.
    b. Finds the main directions of the data and measures how much information each direction holds.
        - Directions show where the data stretches the most.
        - Amounts show how much total information each direction retains.
    c. Ranks these directions from most informative to least informative and keeps only the top ones you select.
    d. Projects your original dataset onto these selected directions to compress the data down to a smaller, simpler format.
    """

    # Fit PCA specifying target preserved variance threshold (e.g., retain 90% of total variance)
    # Alternatively, specify fixed integer component count (e.g., n_components=15)
    pca = PCA(n_components=0.90, random_state=42)

    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    # =========================================================================
    # STEP 3: Variance Retention Analysis
    # =========================================================================
    print_section("3. Explained Variance Ratio & Dimensionality Reduction Metrics")

    var_ratios = pca.explained_variance_ratio_
    # Calculates the cumulative sum to show how much 
    # total variance is captured as you add more components
    # Helps you decide how many components to keep
    cumulative_variance = np.cumsum(var_ratios)

    print(f"Original Feature Dimension : {X_train.shape[1]} features")
    print(f"Compressed Feature Dimension: {pca.n_components_} principal components")
    print(
        f"Dimensionality Reduction   : Compressed by {((X_train.shape[1] - pca.n_components_) / X_train.shape[1]) * 100:.1f}%!"
    )
    print(f"Total Preserved Variance   : {cumulative_variance[-1] * 100:.2f}%")

    # Display Top 5 Principal Components Variance Contributions
    comp_df = pd.DataFrame(
        {
            "Principal Component": [f"PC{i+1}" for i in range(len(var_ratios[:8]))],
            "Individual Variance Ratio": var_ratios[:8],
            "Cumulative Preserved Variance": cumulative_variance[:8],
        }
    )
    print("\n[Top 8 Principal Components Variance Breakdown]")
    print(comp_df.round(4).to_string(index=False))
    

    # =========================================================================
    # STEP 4: Downstream Model Acceleration Test
    # =========================================================================
    print_section("4. Training Acceleration Test: Full Space vs. Compressed PCA Space")

    # Test 1: Logistic Regression on Full 64 Features
    clf_full = LogisticRegression(max_iter=1000, random_state=42)
    start_full = time.time()
    clf_full.fit(X_train_scaled, y_train)
    time_full = time.time() - start_full
    acc_full = accuracy_score(y_test, clf_full.predict(X_test_scaled))

    # Test 2: Logistic Regression on Compressed PCA Features (e.g., 31 dimensions)
    clf_pca = LogisticRegression(max_iter=1000, random_state=42)
    start_pca = time.time()
    clf_pca.fit(X_train_pca, y_train)
    time_pca = time.time() - start_pca
    acc_pca = accuracy_score(y_test, clf_pca.predict(X_test_pca))

    speedup = time_full / time_pca if time_pca > 0 else 0.0

    comparison_df = pd.DataFrame(
        {
            "Feature Representation": ["Original Full Feature Space", "PCA Compressed Space"],
            "Dimensions (Features)": [X_train.shape[1], pca.n_components_],
            "Preserved Variance": ["100.00%", f"{cumulative_variance[-1] * 100:.2f}%"],
            "Training Time (s)": [f"{time_full:.4f}", f"{time_pca:.4f}"],
            "Test Classification Accuracy": [f"{acc_full * 100:.2f}%", f"{acc_pca * 100:.2f}%"],
        }
    )

    print(comparison_df.to_string(index=False))
    print(f"\n⚡ Velocity Improvement: Training was {speedup:.2f}x FASTER on compressed PCA space!")

    print("\n" + "=" * 75)
    print("  SUMMARY FOR PRINCIPAL COMPONENT ANALYSIS")
    print("=" * 75)
    print("  1. Always scale features (StandardScaler) before fitting PCA to avoid scale bias.")
    print("  2. `n_components` as float (0.0 to 1.0): Automatically selects minimum axes")
    print("     needed to retain desired variance percentage (e.g., 0.95).")
    print("  3. Decorrelation: Principal components are strictly orthogonal (uncorrelated),")
    print("     making PCA an excellent preprocessing step to eliminate multicollinearity!")
    print("=" * 75)


if __name__ == "__main__":
    main()

"""
===========================================================================
  1. LOADING HIGH-DIMENSIONAL DIGITS DATASET (8X8 IMAGES)
===========================================================================
Dataset Dimensions : 1797 samples, 64 original features (pixels)
Train / Test Split : 1437 train / 360 test samples

===========================================================================
  2. MATHEMATICAL MECHANICS OF PCA SPACE COMPRESSION
===========================================================================

===========================================================================
  3. EXPLAINED VARIANCE RATIO & DIMENSIONALITY REDUCTION METRICS
===========================================================================
Original Feature Dimension : 64 features
Compressed Feature Dimension: 31 principal components
Dimensionality Reduction   : Compressed by 51.6%!
Total Preserved Variance   : 90.35%

[Top 8 Principal Components Variance Breakdown]
Principal Component  Individual Variance Ratio  Cumulative Preserved Variance
                PC1                     0.1207                         0.1207
                PC2                     0.0958                         0.2165
                PC3                     0.0842                         0.3007
                PC4                     0.0650                         0.3657
                PC5                     0.0486                         0.4143
                PC6                     0.0421                         0.4564
                PC7                     0.0381                         0.4946
                PC8                     0.0340                         0.5286

===========================================================================
  4. TRAINING ACCELERATION TEST: FULL SPACE VS. COMPRESSED PCA SPACE
===========================================================================
    Feature Representation  Dimensions (Features) Preserved Variance Training Time (s) Test Classification Accuracy
Original Full Feature Space                    64             100.00%           0.0842                       96.39%
      PCA Compressed Space                    31              90.35%           0.0312                       96.11%

⚡ Velocity Improvement: Training was 2.70x FASTER on compressed PCA space!

===========================================================================
  SUMMARY FOR PRINCIPAL COMPONENT ANALYSIS
===========================================================================
  1. Always scale features (StandardScaler) before fitting PCA to avoid scale bias.
  2. `n_components` as float (0.0 to 1.0): Automatically selects minimum axes
     needed to retain desired variance percentage (e.g., 0.95).
  3. Decorrelation: Principal components are strictly orthogonal (uncorrelated),
     making PCA an excellent preprocessing step to eliminate multicollinearity!
==========================================================================="""    
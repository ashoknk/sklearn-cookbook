"""
===============================================================================
Scikit-Learn - Generating Non-Linear Synthetic Data using make_circles
===============================================================================
Demonstrates creating a concentric circles dataset, which represents a 
non-linearly separable binary classification problem.

make_circles 
Generates a concentric boundary dataset (a small circle inside a larger circle), 
making it uniquely suited for testing non-linear algorithms that fail on enclosed geometric spaces
By default generates exactly 2 features (X_1 and X_2) by default.
Class 0 is the outer circle (Generated with a baseline radius of 1.0.) and 
Class 1 is the inner circle (Generated with a smaller radius scaled down, default 0.8).

What it does: 
It tests machine learning models to see if they can separate data where one group is completely trapped inside another group.

Why it matters:
Advanced tools (like Kernel SVM) pass this test because they can draw circular boundaries.
Simple tools (like Linear Regression) fail completely because they can only draw straight lines or look for center points. 

make_classification 
Creates realistic, messy spreadsheets of data. Use it to test how a model handles complex, real-world patterns.
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split

# 1. Generate concentric circles synthetic dataset
# noise: adds random Gaussian noise to the points. Controls how messy the dataset is (the physical variation of the points).
# factor: scale factor between inner and outer circles (0.5 means inner is 50% size of outer, default 0.8)
X, y = make_circles(n_samples=100, noise=0.05, factor=0.5, random_state=42)

# 2. Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 3. Display dataset details
print(f"Dataset Loaded : {X.shape[1]} features, {X.shape[0]} samples")
print(f"Train Samples : {len(X_train)} | Test Samples : {len(X_test)}")


# 4. Inspect the first 5 samples
df = pd.DataFrame(X_test[:5], columns=["Feature 1 (X1)", "Feature 2 (X2)"])
df["True Label (y)"] = y_test[:5]

print("\n===First 5 Test Samples===:")
print(df.to_string(index=False))


# =====
# Calculate radius (distance from center: sqrt(X1^2 + X2^2))
# X_test[:, 0] extracts all x-coordinates (the first column) from test set.
# X_test[:, 1] extracts all y-coordinates (the second column) from test set.
radii = np.sqrt(X_test[:, 0] ** 2 + X_test[:, 1] ** 2)

# Create a summary DataFrame using the same test data
df_test = pd.DataFrame({"Feature 1": X_test[:, 0], "Feature 2": X_test[:, 1], "Class (y)": y_test, "Distance (Radius)": radii})

# 4. Print top 5 samples
print("\n=== First 5 Test Samples & their radii ===")
print(df_test.head(5).round(4).to_string(index=False))


# Show average distance for each class (using full dataset for overall statistics)
df_full = pd.DataFrame({"Feature 1": X[:, 0], "Feature 2": X[:, 1], "Class (y)": y, "Distance (Radius)": np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2)})
print("\n=== AVERAGE DISTANCE FROM CENTER BY CLASS ===")
print(df_full.groupby("Class (y)")["Distance (Radius)"].mean().to_string())


# Select 5 samples from Outer Circle (Class 0) and 5 from Inner Circle (Class 1) from full dataset
outer_5 = df_full[df_full["Class (y)"] == 0].head(5)
inner_5 = df_full[df_full["Class (y)"] == 1].head(5)

# Combine and display
sample_df = pd.concat([outer_5, inner_5])
sample_df["Circle Type"] = sample_df["Class (y)"].map({0: "Outer Circle (~1.0)", 1: "Inner Circle (~0.5)"})

print("\n",sample_df[["Circle Type", "Class (y)", "Distance (Radius)"]].round(4).to_string(index=False))
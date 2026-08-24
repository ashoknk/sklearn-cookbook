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
Simple tools (like K-Means) fail completely because they can only draw straight lines or look for center points. 

make_classification 
Creates realistic, messy spreadsheets of data. Use it to test how a model handles complex, real-world patterns.
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split

# 1. Generate concentric circles synthetic dataset
# noise: adds random Gaussian noise to the points
# factor: scale factor between inner and outer circles (0.5 means inner is 50% size of outer, default 0.8)
X, y = make_circles(n_samples=100, noise=0.05, factor=0.5, random_state=42)

# 2. Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 3. Display dataset details
print(f"Dataset Shape : Features {X.shape} | Labels {y.shape}")
print(f"Train Samples : {len(X_train)} | Test Samples : {len(X_test)}")

# 4. Inspect the first 5 samples
df = pd.DataFrame(X_test[:5], columns=["Feature 1 (X1)", "Feature 2 (X2)"])
df["True Label (y)"] = y_test[:5]

print("\nFirst 5 Test Samples:")
print(df.to_string(index=False))


# =====
# Calculate radius (distance from center: sqrt(X1^2 + X2^2))
radii = np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2)

# Create a summary DataFrame
df = pd.DataFrame({"Feature 1": X[:, 0], "Feature 2": X[:, 1], "Class (y)": y, "Distance (Radius)": radii})

# 4. Print top 5 samples
print("\n=== First 5 Test Samples & their radii ===")
print(df.head(5).round(4).to_string(index=False))

# Show average distance for each class
print("\n=== AVERAGE DISTANCE FROM CENTER BY CLASS ===")
print(df.groupby("Class (y)")["Distance (Radius)"].mean().to_string())
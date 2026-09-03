"""
===============================================================================
Scikit-Learn Breast Cancer Dataset Inspection: load_breast_cancer()
===============================================================================
This script demonstrates:
1. Loading the Breast Cancer dataset as a Pandas DataFrame.
2. Separating the feature data from the target variable.
3. Printing the feature and target array dimensions.
4. Displaying sample feature rows and the target class names.
===============================================================================
"""

import pandas as pd
from sklearn.datasets import load_breast_cancer

# 1. Load the dataset
# Setting as_frame=True loads it directly as a Pandas DataFrame structure
cancer_data = load_breast_cancer(as_frame=True)

# 2. Extract the features (X) and the target variable (y)
X = cancer_data.data
y = cancer_data.target

# 3. Print the dimensions (Rows and Columns)
print(f"Features Shape (Rows, Columns): {X.shape}")
print(f"Target Shape: {y.shape}")
print("\n" + "="*50 + "\n")

# Set overall screen/terminal width in characters
pd.set_option("display.width", 100)

# Set maximum width of individual columns
pd.set_option("display.max_colwidth", 8)
# pd.set_option("display.max_columns", None)

# 4. View the first few rows of features
print("First 5 rows of the dataset:")
print(X.head(10))

# 5. Check what you are predicting (Target Classes)
print("\n" + "="*50 + "\n")
print("Target classes (what we are predicting):")
print(cancer_data.target_names) 
# NOTE: 0 = Malignant (cancerous), 1 = Benign (non-cancerous)

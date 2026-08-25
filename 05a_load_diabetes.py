"""
===============================================================================
Scikit-Learn Dataset Inspection: load_diabetes()
===============================================================================
This script demonstrates:
1. Loading the Diabetes dataset with Scikit-Learn.
2. Converting the dataset features into a Pandas DataFrame.
3. Adding the disease progression target as a named column.
4. Displaying the first five samples for selected features and the target.
===============================================================================
"""

import pandas as pd
from sklearn.datasets import load_diabetes

# 1. Load the diabetes dataset object
diabetes = load_diabetes()
# https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html

# 2. Convert features to a Pandas DataFrame for easy viewing
df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
print("df.shape",df.shape)


# 3. Add the target column (disease progression score)
df['Progression'] = diabetes.target

print("\n------------df.head(5)------------")
print(df.head(5))


# Choose the exact columns you want to see
selected_columns = ['age', 'bmi', 'bp', 'Progression']

# 4. Show the first few rows
# print(df.head())
print("\n------------df[selected_columns].head()------------")
print(df[selected_columns].head())


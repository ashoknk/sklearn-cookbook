"""
===============================================================================
Missing Value Imputation with KNNImputer
===============================================================================
This script demonstrates:
1. Creating an Age and Salary DataFrame with a missing salary value.
2. Configuring Scikit-Learn's KNNImputer with two nearest neighbors.
3. Filling the missing value using uniformly weighted neighboring samples.
4. Converting the imputed array back to a Pandas DataFrame and displaying it.
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

# 1. Create a dataset where rows represent people (Age, Salary in thousands)
# Note: The third person is missing their salary
# To fill the missing Salary for row 2 (Age 40), the imputer looks for the closest matches based on the Age column.
# It averages the salaries of those two closest neighbors ((35 + 85) / 2 = 60.0) and uses that to fill the missing slot.
data = pd.DataFrame(
    {"Age":[25,30,35,40], "Salary": [30, 35, np.nan, 85]}
)

# 2. Create the imputer looking at the 2 nearest neighbors (n_neighbors=2)
#  "weights" parameter dictates how much influence each of the chosen neighbors 
# has when calculating the replacement value for a missing data point
# a.With weights="uniform", all neighbors are treated equally
# b.With weights="distance" weights points by the inverse of their distance. 
# Neighbors that are physically closer to your target row will have a much stronger influence 

imputer = KNNImputer(n_neighbors=2, weights="uniform")
# NOTE try k=4

# 3. Fit and transform the dataset
imputed_data = imputer.fit_transform(data)

# 4. Convert back to a DataFrame to view
df_clean = pd.DataFrame(imputed_data, columns=data.columns)

print("Original:")
print(data)
print("\nImputed:")
print(df_clean)

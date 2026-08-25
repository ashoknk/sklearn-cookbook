"""
===============================================================================
Missing Value Imputation with KNNImputer
===============================================================================
This script demonstrates:
1. Creating an Age and Salary DataFrame with a missing salary value.
2. Configuring Scikit-Learn's KNNImputer with two nearest neighbors.
3. Filling the missing value using uniformly weighted neighboring samples.
4. Converting the imputed array back to a Pandas DataFrame and displaying it.


Multivariate Imputation using `KNNImputer` (leverages inter-feature distances).
    Instead of looking at just one column, it looks at the entire row of the missing person. 
    Let's look at this student's profile. They turned in all their homework, got an A on the quiz. 
    Let's find 3 other students with that exact same profile and average their test scores instead
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

# 1. Create a dataset where rows represent people (Age, Salary in thousands)
# Note: The third person is missing their salary
# To fill the missing Salary , the imputer looks for the closest matches based on the Age column.

# Scale Age and Salary so distances are evaluated fairly (or add a 3rd feature like Experience)
# NOTE try chanign the age values and see the np.nan value 
data = pd.DataFrame(
    {
        "Age": [21, 22, 23, 24, 25, 50, 52],
        "Experience_Years": [1, 1, 2, 3, 4, 20, 22],
        "Salary": [44, 45, np.nan, 52, 55, 110, 115]  # Missing salary for row 1
    }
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

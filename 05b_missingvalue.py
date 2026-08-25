"""
===============================================================================
Pandas Missing Value Inspection
===============================================================================
This script demonstrates:
1. Creating a Pandas DataFrame containing missing (`NaN`) values.
2. Displaying the original DataFrame.
3. Counting missing values in each DataFrame column.
4. Counting the total number of missing values in the DataFrame.
===============================================================================
"""

import numpy as np
import pandas as pd

# 1. Create a DataFrame with some missing (NaN) values
data = pd.DataFrame(
    {
        "A": [1, np.nan, 3, np.nan],
        "B": [np.nan, 5, 6, 7],
        "C": [10, 11, np.nan, 13],
        "D": [14, 17, 19, 12]
    }
)

# 2. Count the grand total of missing values
# https://pandas.pydata.org/docs/reference/api/pandas.isna.html
# print(data.isna())

# print(data.isna().sum())

total_columns_withmissing = data.isna().sum().to_dict()
total_missing = data.isna().sum().sum()

print("Original Data:")
print(data)
print(f"\nTotal missing values for each Data column: {total_columns_withmissing}")
print(f"\nTotal missing values in the whole DataFrame: {total_missing}")


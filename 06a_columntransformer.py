"""
===============================================================================
Scikit-Learn Workflow Automation: ColumnTransformer Mechanics
===============================================================================
Automates data preprocessing for datasets with mixed data types (numeric 
and categorical) by applying type-specific transformations in a single, 
streamlined step.

1. Dataset Creation:
   Generates a sample DataFrame containing both numerical ('Age', 'Income') 
   and categorical ('City', 'Weather') columns with missing values (NaNs)

2. Transformer Configuration:
   Sets up a `ColumnTransformer` paired with `make_column_selector` to:
   - Route numerical features (`np.number`) to a mean `SimpleImputer`
   - Route categorical features (`object`) to a most-frequent `SimpleImputer`

3. Execution (`fit_transform`):
   Scans the DataFrame columns dynamically based on data type, calculates 
   imputation statistics (mean/mode), and fills the missing values

4. Data Reconstruction:
   Converts the resulting NumPy array back into a structured DataFrame
   retaining the transformer column sequence (numerical features followed 
   by categorical features)
===============================================================================
"""

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer

# 1. Create a dummy dataset with missing values (NaN)
data = pd.DataFrame({
    'Age': [25, np.nan, 29, 31, 22],               # Numerical
    'Income': [50000, 60000, np.nan, 80000, 45000], # Numerical
    'City': ['New York', 'Paris', 'Paris', np.nan, 'London'], # Categorical/String
    'Weather': ['Sunny', 'Rainy', np.nan, 'Sunny', 'Sunny']  # Categorical/String
})

print("Original Data with NaNs:")
print(data)
print("\n" + "="*40 + "\n")


# 2. Set up the ColumnTransformer using make_column_selector
# It automatically scans data types (numbers vs objects/strings)
processor = ColumnTransformer(transformers=[
    (
        'num_imputer', 
        SimpleImputer(strategy='mean'), 
        make_column_selector(dtype_include=np.number) # Selects Age and Income
    ),
    (
        'cat_imputer', 
        SimpleImputer(strategy='most_frequent'), 
        make_column_selector(dtype_include=object)   # Selects City and Weather
    )
])

# 3. Run the transformer on our data
processed_data = processor.fit_transform(data)

# 4. Convert the output array back to a readable DataFrame
# The order of columns matches the order of transformers (numerical first, then categorical)
columns_order = ['Age', 'Income', 'City', 'Weather']
clean_df = pd.DataFrame(processed_data, columns=columns_order)

print("Processed Data (No NaNs!):")
print(clean_df)

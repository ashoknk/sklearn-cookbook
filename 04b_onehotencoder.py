"""
===============================================================================
One-Hot Feature Encoding: Nominal Categorical Variables
===============================================================================
This script demonstrates:
1. Identifying Nominal Features -> Working with unranked categorical data (`Color`)
2. Dense Matrix Output          -> Using `sparse_output=False` to generate standard 
                                    numeric arrays
3. Feature Column Expansion     -> Mapping binary indicator columns (`Color_Red`, 
                                    `Color_Blue`, `Color_Green`) with `get_feature_names_out`
===============================================================================
"""

import pandas as pd
from sklearn.preprocessing import OneHotEncoder
# https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html

# 1. Make a simple data frame with a color column
data = pd.DataFrame({'Color': ['Red', 'Blue', 'Green', 'Red', 'Green', 'Blue']})

# 2. Create the OneHotEncoder
# sparse_output=False - Dense NumPy array (numpy.ndarray) .Clear grid of 0s and 1s that is easy to read.
encoder = OneHotEncoder(sparse_output=False)

# 3. Fit and transform the color data
encoded_data = encoder.fit_transform(data[['Color']])

# 4. Show the new columns with clear names
feature_names = encoder.get_feature_names_out(['Color'])
encoded_df = pd.DataFrame(
    encoded_data, 
    columns=feature_names, 
    index=data['Color']  # <--- Sets the original color names as row index
)

print(encoded_df)



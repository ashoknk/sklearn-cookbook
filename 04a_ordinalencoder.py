"""
===============================================================================
Ordinal Feature Encoding: Explicit Rank Ordering
===============================================================================
This script demonstrates:
1. Identifying Ordinal Features -> Working with inherently ordered categorical 
                                    data (`Small` < `Medium` < `Large`).
2. Defining Hierarchy           -> Manually passing `categories` to enforce 
                                    mathematical ranking.
3. Integer Transformation       -> Fitting and transforming categorical strings 
                                    into ordered numeric values (0, 1, 2).
===============================================================================
"""

import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

# 1. Make a simple data frame with ordered sizes
data = pd.DataFrame({'Size': ['Medium', 'Small', 'Large', 'Medium','Small', 'Large']})

# 2. Define the exact order from smallest to largest
size_order = [['Small', 'Medium', 'Large']]

# 3. Create the encoder with the specific order
encoder = OrdinalEncoder(categories=size_order)

# 4. Fit and transform the data
data['Size_Encoded'] = encoder.fit_transform(data[['Size']])


print(data)

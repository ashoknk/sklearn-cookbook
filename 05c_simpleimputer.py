"""
===============================================================================
Missing Value Imputation with SimpleImputer
===============================================================================
This script demonstrates:
1. Creating a Salary DataFrame with a missing value and an extreme outlier.
2. Configuring Scikit-Learn's SimpleImputer with the median strategy.
3. Fitting the imputer and replacing the missing Salary value.
4. Displaying the learned median statistic and the imputed DataFrame.

SimpleImputer is a scikit-learn class used to fill in missing values in a dataset by replacing placeholders 
like NaN with statistical values such as the mean, median, most frequent value, or a fixed constant

Univariate Imputation using `SimpleImputer` (calculates per-column statistic).
    It completely ignores all other columns.
    I don't care who you sit next to or what your homework grades look like. 
    The class average was 75%, so your score is 75%.

strategy="median"
    The exact middle value when the data is sorted.
    Robust/Immune (outliers do not shift the middle).

strategy="mean"
    The arithmetic average of all non-missing values.
    Highly sensitive (extreme numbers drag the mean).
===============================================================================
"""
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

# 1. Create data with a missing value and an extreme outlier (1000)
data = pd.DataFrame({"Salary": [30, 40, np.nan, 50, 1000]})

# 2. Create the imputer using the median strategy
imputer = SimpleImputer(strategy="median")
# https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html


# 3. Fit and transform the data
# NOTE fit_transform return type is <class 'numpy.ndarray'>. 
some_array = imputer.fit_transform(data[["Salary"]])
print(some_array)
print(type(some_array))


data["Salary_Imputed_median"] = imputer.fit_transform(data[["Salary"]])
print("imputer.statistics_", imputer.statistics_, type(imputer.statistics_))
print("\n",data)


#  (strategy='mean') is the default configuration for SimpleImputer, 
#  but it not recommended here because it is heavily skewed by the outlier (1000.0)
imputer_mean = SimpleImputer(strategy="mean")
data["Salary_Imputed_mean"] = imputer_mean.fit_transform(data[["Salary"]])
print("\n",data)

"""
===============================================================================
Iris Data Inspection & Target Label Mapping Demo
===============================================================================
This script guides learners through:
1. Data Inspection   -> Viewing feature dimensions and raw numerical measurements.
2. Label Translation -> Converting integer classes (0, 1, 2) to species names.
3. Model Fitting     -> Running LogisticRegression on raw features without scaling.
4. Output Comparison -> Printing Actual vs. Predicted labels in Pandas DataFrames.

 The steps: some data load() --> some model() --> train_test_split() --> fit(X_train, y_train) -> predict(X_test) 
===============================================================================
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
# https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
from sklearn.linear_model import LogisticRegression
# https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
import pandas as pd

# 1. Load the simple dataset directly into X and y
# NOTE another way to load -  iris_df = load_iris(as_frame=True)
# NOTE another way of doing - X, y = load_iris(return_X_y=True)
iris = load_iris()
X = iris.data # NOTE Same as X = iris['data']
y = iris.target # NOTE Same as  y = iris['target']

# 2. Split the data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Initialize and fit the model
model = LogisticRegression(max_iter=200) # Increased max_iter to ensure convergence
model.fit(X_train, y_train)

# 4. Predict the labels
y_pred = model.predict(X_test)

# Print the first 10 actual vs predicted values
print("\nActual  |  Predicted")
print("--------------------")
for actual, predicted in zip(y_test[:10], y_pred[:10]):
    print(f"   {actual}    |     {predicted}")


# ----------------------------------
#NOTE Just another way to displaying data
# Using DataFrame - Print the first 10 actual vs predicted values 
comparison_df = pd.DataFrame({
    'Actual': y_test[:10],
    'Predicted': y_pred[:10]
})

print("--------------------")
print(comparison_df)


# ----------------------------------
species_names = iris.target_names  # This holds ['setosa', 'versicolor', 'virginica']

# 3. Map the number arrays to name arrays for the first 10 samples
actual_names = species_names[y_test[:10]]
predicted_names = species_names[y_pred[:10]]

# 4. Create and print the clean comparison DataFrame
comparison_df2 = pd.DataFrame({
    'Actual Species': actual_names,
    'Predicted Species': predicted_names
})

print("--------------------")
print(comparison_df2)
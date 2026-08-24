"""
===============================================================================
Iris Dataset Exploration & Structural Data Inspection
===============================================================================
This script demonstrates:
1. Feature & Target Inspection -> Viewing feature names, numeric measurements, 
                                  and target arrays 
2. Target Label Translation    -> Mapping integer class indices (0, 1, 2) 
                                  to string species names 
3. Class Distribution          -> Enumerating unique species names and index keys
4. Pandas Integration          -> Loading raw Iris data directly as a 
                                  Pandas DataFrame using `as_frame=True` 
===============================================================================
"""

from sklearn.datasets import load_iris
# https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html
# Load the iris dataset
iris = load_iris()

# Print the list of feature names
print("Feature Names:")
print(iris.feature_names)

# View feature data (measurements)
print("Data (first 3 rows):")
print(iris.data[:3])


print("\n First 3 Targets:")
print(iris.target[:3])  # Display the first 3 target labels NOTE Not very reader friendly 


# Map the first 3 numbers in iris.target to their string labels
target_labels = iris.target_names[iris.target]

print("\nFirst 3 Targets text labels:")
print(target_labels[:3])


print("\nUnique Target Labels:")
for i, class_name in enumerate(iris.target_names):
        print(f"Class {i}: {class_name}")


# View target names (species names)
print("\n Unique Target Names:")
print(iris.target_names)


# =============================
# Load data as a pandas object
iris_df = load_iris(as_frame=True)
df = iris_df.frame

# Display the first few rows
print("\nDisplay the first few rows using Pandas:")
print(df.head())


# In the Iris dataset, all four features are measured in centimeters and 
# share a relatively similar scale (values ranging roughly from 0.1 cm to 7.9 cm).

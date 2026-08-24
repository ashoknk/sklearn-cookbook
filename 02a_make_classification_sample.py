"""
===============================================================================
Scikit-Learn make_classification Demo
===============================================================================

This code runs make_classification twice with a fixed random state, 
and twice without one, displaying the first 2 generated rows of data for each run.
"""
from sklearn.datasets import make_classification
# https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_classification.html

# --- Scenario A: With random_state=42 (Locked Seed) ---
# Running this multiple times will ALWAYS yield identical data.
X_fixed_run1, _ = make_classification(n_samples=5, n_features=2, n_informative=2, n_redundant=0, random_state=42)
X_fixed_run2, _ = make_classification(n_samples=5, n_features=2, n_informative=2, n_redundant=0, random_state=42)

# --- Scenario B: Without random_state (Random Seed) ---
# Running this will yield COMPLETELY DIFFERENT data on every execution.
X_rand_run1, _ = make_classification(n_samples=5, n_features=2, n_informative=2, n_redundant=0, random_state=None)
X_rand_run2, _ = make_classification(n_samples=5, n_features=2, n_informative=2, n_redundant=0, random_state=None)

# --- Displaying the Differences ---
print("=== Scenario A (With random_state=42) ===")
print(f"Run 1 (First 2 rows):\n{X_fixed_run1[:2]}\n")
print(f"Run 2 (First 2 rows):\n{X_fixed_run2[:2]}\n")

print("=== Scenario B (Without random_state) ===")
print(f"Run 1 (First 2 rows):\n{X_rand_run1[:2]}\n")
print(f"Run 2 (First 2 rows):\n{X_rand_run2[:2]}")

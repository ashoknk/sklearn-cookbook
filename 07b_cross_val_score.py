"""
===============================================================================
Scikit-Learn - Why Use cross_val_score?
===============================================================================
- Reduces Bias: Avoids misleading performance metrics caused by a single, 
  random train-test split.
- Measures Stability: Displays the standard deviation to reveal performance 
  volatility across different data folds.
===============================================================================
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

# 1. Load a sample dataset (classification problem)
data = load_iris()
X = data.data  # Features
y = data.target  # Labels

# 2. Initialize the machine learning model
model = RandomForestClassifier(n_estimators=100, random_state=42)

# 3. Apply cross_val_score
# cv=5 splits the data into 5 folds. By default, it uses StratifiedKFold for classification.
scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")

# 4. Display the results
print("Scores for each fold:", scores)
print(f"Mean Accuracy: {scores.mean():.4f}")
print(f"Standard Deviation: {scores.std():.4f}")


"""
===============================================================================
Scikit-Learn - Comparison of accuracy_score vs cross_val_score?
`accuracy_score` evaluates a single set of predicted labels against true labels, 
`cross_val_score` automates training and evaluating a model across multiple data folds to test generalization
===============================================================================
accuracy_score:
- Module: sklearn.metrics
- Inputs: y_true, y_pred
- Output: A single score (fraction of correct predictions)
- Behavior: Evaluates predictions against ground truth for a given dataset split.

cross_val_score:
- Module: sklearn.model_selection
- Inputs: estimator, X, y
- Output: An array of k evaluation scores
- Behavior: Automatically splits data into k folds, iteratively trains on k-1 
  folds, and evaluates on the remaining fold.
"""

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# 1. Split data into a single train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Train the model on training data
model.fit(X_train, y_train)

# 3. Predict on test data
y_pred = model.predict(X_test)

# 4. Apply accuracy_score
score = accuracy_score(y_test, y_pred)

# 5. Display the results
print("Accuracy score:", score)
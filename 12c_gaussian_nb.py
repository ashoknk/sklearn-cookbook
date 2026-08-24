"""
===============================================================================
Continuous Feature Classification: Gender Prediction via Gaussian Naive Bayes
===============================================================================
This script demonstrates classification on continuous numerical features:
1. Continuous Feature Handling: Modeling real-valued inputs (e.g., height, weight) 
   using normal (Gaussian) distributions, unlike discrete word counts in MultinomialNB.
2. Model Training: Fitting a GaussianNB classifier on continuous physical metrics.
3. Test Inference: Predicting categorical targets ('Male' vs. 'Female') for unseen 
   numerical measurements.
===============================================================================

GaussianNB expects continuous numerical features (like height, temperature, or stock prices), 
whereas MultinomialNB expects discrete counts (like word frequencies)."""

import numpy as np
from sklearn.naive_bayes import GaussianNB

# 1. Sample continuous data (e.g., [Height in cm, Weight in kg])
X_train = np.array(
    [[180, 85], [175, 75], [160, 55], [155, 50], [185, 90], [162, 52]]
)
y_train = np.array(["Male", "Male", "Female", "Female", "Male", "Female"])

# 2. Train the Gaussian Naive Bayes model
model = GaussianNB()
model.fit(X_train, y_train)

# 3. Test with new data
X_test = np.array([[178, 80], [158, 54]])
predictions = model.predict(X_test)

print(predictions)  # Output: ['Male' 'Female']

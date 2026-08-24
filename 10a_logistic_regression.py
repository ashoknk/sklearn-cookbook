"""
===============================================================================
Introduction to Binary Classification Metrics: Log Loss & ROC-AUC
===============================================================================
This introductory script demonstrates:
1. Creating a synthetic 2-feature dataset for binary classification.
2. Training a basic Logistic Regression model.
3. Obtaining prediction probabilities using .predict_proba().
4. Calculating Log Loss (Cross-Entropy) and ROC-AUC Score to evaluate performance.

Log Loss (Cross-Entropy Loss):
- Measures how close predicted probabilities are to the true binary labels (0 or 1).
- Lower log_loss indicates better, more confident predictions (0.0 is perfect).

ROC-AUC Score:
- Measures the model's ability to rank positive cases higher than negative ones.
- Ranges from 0.5 (random guessing) to 1.0 (perfect classification).

log_loss and roc_auc_score are dataset-level aggregate metrics. They require a complete set of predictions and 
    true labels across an entire dataset (or test split) to calculate a single summary score.

predict_proba() produces individual predictions: It outputs raw probability scores for each specific sample independently. 
    Printing five rows in the console was done purely for display purposes to keep the terminal output short and easy to read.
     Underneath, y_proba contained predictions for all test samples
===============================================================================
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


def main():
    print("===========================================================================")
    print("  1. GENERATING SIMPLE BINARY DATASET & TRAINING MODEL")
    print("===========================================================================")

    # 1. Generate simple synthetic data (2 features, 100 samples)
    X, y = make_classification(
        n_samples=100,
        n_features=2,
        n_redundant=0,
        n_informative=2,
        random_state=42,
    )

    # 2. Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42
    )

    # 3. Fit a simple Logistic Regression model
    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)

    print("Model Training Complete.")
    print(f"Test Samples: {len(y_test)}")

    print("\n===========================================================================")
    print("  2. EXTRACTING PROBABILITIES (.predict_proba())")
    print("===========================================================================")

    """
    1. Extracting Probabilities (.predict_proba()):
    In binary classification, the model assigns every sample a percentage 
    chance of belonging to Class 0 or Class 1:

    - P(y=0): The probability (confidence) that the sample belongs to Class 0.
    - P(y=1): The probability (confidence) that the sample belongs to Class 1.

    ex.  True Label: 0 (This is the actual answer in the real world).
    P(y=0): 0.9846 (The model gives a 98.46% chance that this is Class 0).
    P(y=1): 0.0154 (The model gives a 1.54% chance that this is Class 1).
    """
    # Predict raw probabilities for the test set
    # Returns matrix with shape [n_samples, 2]: [P(y=0), P(y=1)]
    y_proba = model.predict_proba(X_test)

    print("First 5 Test Predictions:")
    for i in range(5):
        print(
            f"Sample {i+1} | True Label: {y_test[i]} | P(y=0): {y_proba[i, 0]:.4f} | P(y=1): {y_proba[i, 1]:.4f}"
        )

    print("\n===========================================================================")
    print("  3. EVALUATING LOG LOSS & ROC-AUC SCORE")
    print("===========================================================================")

    """
    2. Evaluating Log Loss:
    Log Loss measures how confident and accurate your model's probabilities are.
    
    - Range: 0.0 to Infinity
    - Ideal Score: 0.0 (Perfect accuracy with 100% confidence)
    
    Interpretation:
    - ex.A score like 0.0916 is extremely good, indicating very low prediction error.
    """
    # Calculate Log Loss (takes full probability matrix or P(y=1))
    test_log_loss = log_loss(y_test, y_proba)


    """
    3. Evaluating ROC-AUC Score:
    ROC-AUC measures how well the model ranks positive cases higher than negative cases.

    - Range: 0.5 (Random guessing / useless model) to 1.0 (Perfect ranking)
    - Ideal Score: 1.0

    Interpretation:
    - A score of 1.0000 means perfect separation.
    - Sorting all test samples by P(y=1) places every true Class 1 sample 
        higher than every true Class 0 sample with zero ranking errors.
    """
    # Calculate ROC-AUC Score (takes probabilities of the positive class: P(y=1))
    test_roc_auc = roc_auc_score(y_test, y_proba[:, 1])

    print(f"Test Log Loss  : {test_log_loss:.4f}  (Lower is better, ideal = 0.0)")
    print(f"Test ROC-AUC   : {test_roc_auc:.4f}  (Higher is better, ideal = 1.0)")


if __name__ == "__main__":
    main()


"""
===========================================================================
  1. GENERATING SIMPLE BINARY DATASET & TRAINING MODEL
===========================================================================
Model Training Complete.
Test Samples: 30

===========================================================================
  2. EXTRACTING PROBABILITIES (.predict_proba())
===========================================================================
First 5 Test Predictions:
Sample 1 | True Label: 0 | P(y=0): 0.9846 | P(y=1): 0.0154
Sample 2 | True Label: 1 | P(y=0): 0.0709 | P(y=1): 0.9291
Sample 3 | True Label: 1 | P(y=0): 0.0218 | P(y=1): 0.9782
Sample 4 | True Label: 0 | P(y=0): 0.9446 | P(y=1): 0.0554
Sample 5 | True Label: 1 | P(y=0): 0.0187 | P(y=1): 0.9813

===========================================================================
  3. EVALUATING LOG LOSS & ROC-AUC SCORE
===========================================================================
Test Log Loss  : 0.0916  (Lower is better, ideal = 0.0)
Test ROC-AUC   : 1.0000  (Higher is better, ideal = 1.0)
"""    
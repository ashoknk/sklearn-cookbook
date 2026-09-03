"""
===============================================================================
Rigorous Model Evaluation: Beyond Accuracy (Imbalanced Metrics)
===============================================================================
This script demonstrates:
1. Generating an imbalanced binary classification dataset (90% Class 0, 10% Class 1).
2. The "Accuracy Paradox": Why accuracy fails as an evaluation metric on skewed data.
3. Evaluating Precision, Recall, and F1-Score via `classification_report`.
4. Measuring rank discrimination performance using Area Under the ROC Curve (ROC-AUC).
5. Extracting True Negatives, False Positives, False Negatives, and True Positives
   via `ConfusionMatrixDisplay` text formatting.
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Generating Imbalanced Synthetic Dataset")

    # -------------------------------------------------------------------------
    # DATASET MECHANICS:
    # - n_samples = 1000, weights=[0.90, 0.10]: Creates 90% Class 0, 10% Class 1.
    # - Simulates real-world high-stakes tasks like Fraud Detection or Cancer Diagnosis.
    # -------------------------------------------------------------------------
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        weights=[0.90, 0.10],
        random_state=42,
    )

    # Stratified split preserves the 90/10 target imbalance in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Total Test Samples: {len(y_test)}")
    print(f"  Class 0 (Majority / Negative): {(y_test == 0).sum()} samples (90%)")
    print(f"  Class 1 (Minority / Positive): {(y_test == 1).sum()} samples (10%)")
    

    # =========================================================================
    # STEP 2: The Accuracy Paradox
    # =========================================================================
    print_section("2. Model Training & The Accuracy Paradox")

    # Train a Logistic Regression model with class_weight='balanced' to handle skew
    model = LogisticRegression(class_weight="balanced", random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    # The [:, 1] is used because predict_proba() returns a 2D array with probabilities for all classes, but we only need the probability for the positive class (Class 1).
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    """
      ===============================================================================
      UNDERSTANDING y_test, y_pred, AND y_proba to understand ROC-AUC
      ===============================================================================
      1. y_test (The Ground Truth):
        - The actual true answers from your dataset.
        - Example: [0, 0, 1] (Healthy, Healthy, Sick)

      2. y_proba (The Confidence Score):
        - The model's raw estimated probability that a sample belongs to Class 1.
        - Outputs numbers continuously between 0.0 and 1.0.
        - Example: [0.10, 0.40, 0.85] (10% chance, 40% chance, 85% chance)

      3. y_pred (The Final Decision):
        - The hard binary prediction (0 or 1).
        - By default, if y_proba >= 0.50, y_pred becomes 1.
        - Example: [0, 0, 1]

      Summary:
      `y_proba` is the raw score before making a hard cutoff, while `y_pred` is the
      final yes/no decision."""

    # ACCURACY PARADOX CONCEPT:
    # A "dummy" model predicting Class 0 for every row gets 90% accuracy automatically!
    # Therefore, accuracy is completely misleading for imbalanced datasets.
    raw_acc = (y_pred == y_test).mean() # Calculates the proportion of correct predictions made by the model
    dummy_acc = (y_test == 0).mean() # Accuracy score achieved if a model simply predicted Class 0 for every single data point without learning any patterns

    print(f"  Model Raw Accuracy Score : {raw_acc * 100:.2f}%")
    print(f"  Dummy Model Accuracy     : {dummy_acc * 100:.2f}%  (Always predicts Class 0)")
    

    # =========================================================================
    # STEP 3: Confusion Matrix Breakdown
    # =========================================================================
    print_section("3. Confusion Matrix Breakdown")

    # MATHEMATICAL DEFINITIONS:
    # - True Negatives  (TN): Correctly identified Class 0 (Non-Fraud / Healthy)
    # - False Positives (FP): Incorrectly flagged Class 0 as Class 1 (Type I Error / False Alarm)
    # - False Negatives (FN): Missed Class 1 cases (Type II Error / Undetected Hazard!)
    # - True Positives  (TP): Correctly identified Class 1 (Fraud Detected / Medical Positive)
    
    # confusion_matrix - Compute confusion matrix to evaluate the accuracy of a classification.
    # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Format confusion matrix for CLI printing using ConfusionMatrixDisplay
    # ConfusionMatrixDisplay
    # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html
    cmd = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Class 0", "Class 1"])

    print("Confusion Matrix Array [ [TN, FP], [FN, TP] ]:")
    print(cm)
    print(f"\n  True Negatives  (TN) : {tn:3d}  (Correctly rejected majority)")
    print(f"  False Positives (FP) : {fp:3d}  (False Alarm / Type I Error)")
    print(f"  False Negatives (FN) : {fn:3d}  (Missed Hazard / Type II Error)")
    print(f"  True Positives  (TP) : {tp:3d}  (Correctly caught minority)")
    

    # =========================================================================
    # STEP 4: Precision, Recall, F1-Score, and ROC-AUC
    # =========================================================================
    print_section("4. Advanced Metric Suite (Precision, Recall, F1, ROC-AUC)")

    # 1. PRECISION = TP / (TP + FP)
    #    - Out of all positive predictions made by the model, how many were actually positive?
    #    - Measures exactness/purity. High precision means LOW false alarm rate.
    #    - Goal: Maximize Precision when False Positives are costly (e.g., Email Spam filter).
    #
    # 2. RECALL (Sensitivity) = TP / (TP + FN)
    #    - Out of all true positive cases in reality, how many did the model manage to catch?
    #    - Measures completeness/coverage. High recall means LOW missed hazard rate.
    #    - Goal: Maximize Recall when False Negatives are catastrophic (e.g., Disease screening).
    #
    # 3. F1-SCORE = 2 * (Precision * Recall) / (Precision + Recall)
    #    - Harmonic mean of Precision and Recall.
    #    - Penalizes extreme trade-offs (e.g., 99% Recall with 5% Precision yields a low F1).
    # A high F1 score is better.
    #   A higher score indicates that your model strikes a strong balance between finding all relevant instances 
    #   and avoiding false alarms
    #
    # 4. ROC-AUC (Receiver Operating Characteristic - Area Under Curve)
    #    - Evaluates model capability across ALL possible probability thresholds (0.0 to 1.0).
    #    - Measures the probability that the model ranks a randomly chosen positive sample
    #      higher than a randomly chosen negative sample.
    #     - Scale: 0.5 = Random guessing, 1.0 = Perfect ranking discrimination.
    # Instead of evaluating a single hard cutoff (like 50%), ROC-AUC checks how well
    # the model ranks probabilities across EVERY possible cutoff from 0.0 to 1.0.
    
    # Higher ROC-AUC means better separation (ranking accuracy), not higher values.
    # The model successfully assigns higher probabilities to true Class 1 items than it does to Class 0 items. 
    # It clearly distinguishes between the two groups.  

    # Intuitive Calculation Rule:
    # If you randomly pick one actual positive patient (Class 1) and one actual
    # negative patient (Class 0), ROC-AUC calculates the percentage of time your
    # model assigns a higher `y_proba` to the positive patient.

    #     Example:
    # - Pick 1 cancer patient, 1 healthy patient
    # - Cancer patient gets 85% probability
    # - Healthy patient gets 20% probability
    # - Model ranked correctly!

    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    print(f"  Precision Score : {precision:.4f}  (Purity of positive alarms)")
    print(f"  Recall Score    : {recall:.4f}  (Coverage of true positive cases)")
    print(f"  ROC-AUC Score   : {roc_auc:.4f}  (Global probability ranking quality)")

    # =========================================================================
    # STEP 5: Classification Report
    # =========================================================================
    print_section("5. Full Scikit-Learn Classification Report")

    # classification_report computes per-class precision, recall, f1-score, and support
    report = classification_report(
        y_test, y_pred, target_names=["Class 0 (Majority)", "Class 1 (Minority)"]
    )
    print(report)

    print("=" * 75)
    print("  SUMMARY FOR IMBALANCED METRIC SELECTION")
    print("=" * 75)
    print("  1. Never rely on Raw Accuracy when target distributions are imbalanced.")
    print("  2. Use Precision when minimizing False Positives is the priority.")
    print("  3. Use Recall when minimizing False Negatives (missed risks) is critical.")
    print("  4. Use ROC-AUC to evaluate raw probability ranking independent of decision threshold.")
    print("=" * 75)


if __name__ == "__main__":
    main()

"""
===========================================================================
  1. GENERATING IMBALANCED SYNTHETIC DATASET
===========================================================================
Total Test Samples: 200
  Class 0 (Majority / Negative): 180 samples (90%)
  Class 1 (Minority / Positive): 20 samples (10%)

===========================================================================
  2. MODEL TRAINING & THE ACCURACY PARADOX
===========================================================================
  Model Raw Accuracy Score : 86.50%
  Dummy Model Accuracy     : 90.00%  (Always predicts Class 0)

===========================================================================
  3. CONFUSION MATRIX BREAKDOWN
===========================================================================
Confusion Matrix Array [ [TN, FP], [FN, TP] ]:
[[156  24]
 [  3  17]]

  True Negatives  (TN) : 156  (Correctly rejected majority)
  False Positives (FP) :  24  (False Alarm / Type I Error)
  False Negatives (FN) :   3  (Missed Hazard / Type II Error)
  True Positives  (TP) :  17  (Correctly caught minority)

===========================================================================
  4. ADVANCED METRIC SUITE (PRECISION, RECALL, F1, ROC-AUC)
===========================================================================
  Precision Score : 0.4146  (Purity of positive alarms)
  Recall Score    : 0.8500  (Coverage of true positive cases)
  ROC-AUC Score   : 0.9419  (Global probability ranking quality)

===========================================================================
  5. FULL SCIKIT-LEARN CLASSIFICATION REPORT
===========================================================================
                   precision    recall  f1-score   support

Class 0 (Majority)       0.98      0.87      0.92       180
Class 1 (Minority)       0.41      0.85      0.55        20

          accuracy                           0.86       200
         macro avg       0.70      0.86      0.74       200
      weighted avg       0.92      0.86      0.88       200

===========================================================================
  SUMMARY FOR IMBALANCED METRIC SELECTION
===========================================================================
  1. Never rely on Raw Accuracy when target distributions are imbalanced.
  2. Use Precision when minimizing False Positives is the priority.
  3. Use Recall when minimizing False Negatives (missed risks) is critical.
  4. Use ROC-AUC to evaluate raw probability ranking independent of decision threshold.
==========================================================================="""    
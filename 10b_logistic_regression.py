"""
===============================================================================
Linear Binary Classification Frameworks: Logistic Regression & Probabilities
===============================================================================
This script demonstrates:
1. Training a LogisticRegression classifier on the Breast Cancer dataset.
2. Comparing hard class predictions (.predict()) vs probability outputs (.predict_proba()).
3. Understanding how the Sigmoid function maps linear scores to probabilities.
4. Deep explanation of Cross-Entropy Loss (Log Loss) and decision boundaries.

Sigmoid Function:
- Applied internally during model.fit(...) to map linear combinations to 
  probabilities between 0 and 1.
- Output explicitly via model.predict_proba(X_test_scaled).

Cross-Entropy Loss (Log Loss):
- Used internally as the loss function during training optimization.
- Evaluated explicitly via log_loss(y_test, y_proba).

===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Loading Dataset & Preparing Scaled Data")

    # Load Breast Cancer dataset (Binary Classification)
    # Target y: 0 = Malignant, 1 = Benign
    cancer = load_breast_cancer(as_frame=True)
    X = cancer.data
    y = cancer.target

    # Split into 80% Train and 20% Test using stratification to preserve class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Feature scaling is crucial for gradient-based optimization in Logistic Regression!
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Dataset Loaded : {X.shape[1]} features, {X.shape[0]} samples")
    print(f"Target Distribution: {dict(pd.Series(y).value_counts())}")
    print(f"  Class 0 (Malignant) : {(y == 0).sum()} samples")
    print(f"  Class 1 (Benign)    : {(y == 1).sum()} samples")
    

    # =========================================================================
    # STEP 2: Train Logistic Regression Model
    # =========================================================================
    print_section("2. Training LogisticRegression Classifier")

    # CONCEPTUAL / MATHEMATICAL MECHANICS OF LOGISTIC REGRESSION:
    # 1. Linear Combination (Logit Score):
    #    z = w_1*x_1 + w_2*x_2 + ... + w_p*x_p + b = (W^T * X) + b
    #
    # 2. Sigmoid Activation Function:
    #    P(y = 1 | X) = σ(z) = 1 / (1 + e^(-z))
    #    Maps any continuous value z (-∞ to +∞) into a valid probability range [0.0, 1.0].
    #
    # 3. Cross-Entropy Loss (Log Loss):
    #    L(W, b) = - (1/N) * sum[ y_i * log(p_i) + (1 - y_i) * log(1 - p_i) ]
    #    - If true y = 1 and p -> 1, loss -> 0 (heavily rewards correct confident predictions).
    #    - If true y = 1 and p -> 0, loss -> ∞ (exponentially penalizes wrong confident predictions!).
    #    - Optimization algorithms (like L-BFGS) compute gradients of Log Loss to learn weights W and b.

    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)

    print("\n[Model Training Complete]")
    print(f"Intercept (Bias term 'b') : {model.intercept_[0]:.4f}")
    print(f"Learned Weight Coefficients: {model.coef_.shape[1]} feature weights")
    

    # =========================================================================
    # STEP 3: Hard Predictions (.predict()) vs Probabilities (.predict_proba())
    # =========================================================================
    print_section("3. Inspection: .predict() vs .predict_proba()")

    # CONCEPTUAL DIFFERENCE:
    # - .predict_proba(X): Returns an [N, 2] matrix where:
    #   * Column 0: Probability that sample belongs to Class 0 (P(y = 0))
    #   * Column 1: Probability that sample belongs to Class 1 (P(y = 1))
    #   * Note: P(y = 0) + P(y = 1) = 1.0 ALWAYS.
    #
    # - .predict(X): Applies a default threshold cut-off (usually 0.50):
    #   * If P(y = 1) >= 0.50 -> Output Class 1
    #   * If P(y = 1) <  0.50 -> Output Class 0

    y_proba = model.predict_proba(X_test_scaled)
    y_pred = model.predict(X_test_scaled)

    # Build a comparison table for the first 8 test samples
    results_df = pd.DataFrame(
        {
            "True Label (y)": y_test.values[:8],
            "P(Malignant / 0)": y_proba[:8, 0],
            "P(Benign / 1)": y_proba[:8, 1],
            "Predicted Class": y_pred[:8],
            "Decision Rule": [
                "Class 1 (P >= 0.5)" if p >= 0.5 else "Class 0 (P < 0.5)"
                for p in y_proba[:8, 1]
            ],
        }
    )

    print("\n[Sample Output: First 8 Test Cases]")
    print(results_df.round(4).to_string(index=False))
    

    # =========================================================================
    # STEP 4: Probability Loss Evaluation (Log Loss & ROC-AUC)
    # =========================================================================
    print_section("4. Evaluating Probability Performance (Log Loss & ROC-AUC)")

    # Log Loss evaluates raw probability quality rather than just binary accuracy.
    # Lower log_loss means the model is both accurate AND confident!
    test_log_loss = log_loss(y_test, y_proba)
    test_roc_auc = roc_auc_score(y_test, y_proba[:, 1])

    print(f"  Test Cross-Entropy (Log Loss) : {test_log_loss:.4f}  (Lower is better)")
    print(f"  Test ROC-AUC Score            : {test_roc_auc:.4f}  (1.0 is perfect rank ordering)")

    # =========================================================================
    # STEP 5: Decision Threshold Customization Concept
    # =========================================================================
    print_section("5. Advanced Concept: Customizing Decision Thresholds")

    # Why change threshold from default 0.50?
    # In medical diagnosis (like Cancer detection), a False Negative (saying Benign when it's Malignant)
    # is far more dangerous than a False Positive.
    # We can lower the threshold for Class 0 (or adjust the P(y=1) cutoff) to prioritize high RECALL!

    custom_threshold = 0.70  # Require 70% confidence for Benign before flagging safe
    custom_pred = (y_proba[:, 1] >= custom_threshold).astype(int)

    print(f"  Default Threshold (0.50) Benign Predictions : {(y_pred == 1).sum()}")
    print(f"  Strict Threshold  (0.70) Benign Predictions : {(custom_pred == 1).sum()}  (More Conservative!)")

    print("\n" + "=" * 75)
    print("  SUMMARY FOR LOGISTIC REGRESSION")
    print("=" * 75)
    print("  1. Logistic Regression fits a linear plane that passes through Sigmoid: σ(z).")
    print("  2. Optimized via Log Loss, which heavily penalizes wrong & confident predictions.")
    print("  3. Always use .predict_proba() when risk sensitivity demands custom decision thresholds!")
    print("=" * 75)


if __name__ == "__main__":
    main()

"""
===========================================================================
  1. LOADING DATASET & PREPARING SCALED DATA
===========================================================================
Dataset Loaded : 30 features, 569 samples
Target Distribution: {1: 357, 0: 212}
  Class 0 (Malignant) : 212 samples
  Class 1 (Benign)    : 357 samples

===========================================================================
  2. TRAINING LOGISTICREGRESSION CLASSIFIER
===========================================================================

[Model Training Complete]
Intercept (Bias term 'b') : -0.2974
Learned Weight Coefficients: 30 feature weights

===========================================================================
  3. INSPECTION: .PREDICT() VS .PREDICT_PROBA()
===========================================================================

[Sample Output: First 8 Test Cases]
 True Label (y)  P(Malignant / 0)  P(Benign / 1)  Predicted Class      Decision Rule
              1            0.0000         1.0000                1  Class 1 (P >= 0.5)
              0            0.9998         0.0002                0   Class 0 (P < 0.5)
              0            0.9996         0.0004                0   Class 0 (P < 0.5)
              1            0.0003         0.9997                1  Class 1 (P >= 0.5)
              1            0.0001         0.9999                1  Class 1 (P >= 0.5)
              1            0.0016         0.9984                1  Class 1 (P >= 0.5)
              0            0.9989         0.0011                0   Class 0 (P < 0.5)
              0            0.9898         0.0102                0   Class 0 (P < 0.5)

===========================================================================
  4. EVALUATING PROBABILITY PERFORMANCE (LOG LOSS & ROC-AUC)
===========================================================================
  Test Cross-Entropy (Log Loss) : 0.0768  (Lower is better)
  Test ROC-AUC Score            : 0.9974  (1.0 is perfect rank ordering)

===========================================================================
  5. ADVANCED CONCEPT: CUSTOMIZING DECISION THRESHOLDS
===========================================================================
  Default Threshold (0.50) Benign Predictions : 73
  Strict Threshold  (0.70) Benign Predictions : 71  (More Conservative!)

===========================================================================
  SUMMARY FOR LOGISTIC REGRESSION
===========================================================================
  1. Logistic Regression fits a linear plane that passes through Sigmoid: σ(z).
  2. Optimized via Log Loss, which heavily penalizes wrong & confident predictions.
  3. Always use .predict_proba() when risk sensitivity demands custom decision thresholds!
===========================================================================
"""    
"""
===============================================================================
Scikit-Learn Estimator API: Why Preprocessing Matters
===============================================================================
This script compares model behavior WITH and WITHOUT StandardScaler().
It demonstrates:
1. Running LogisticRegression directly on raw features.
2. The 3-step Transformer pattern: 
   some data load() --> some model() --> train_test_split() --> * fit(X_train) -> * transform(X_train) -> * transform(X_test) -> predict(X_test) 
3. How scaling normalizes features and alters model weight parameters.
===============================================================================
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
# https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html


def main():
    print("=" * 70)
    print("  SCIKIT-LEARN ESTIMATOR API: WITH vs. WITHOUT SCALING")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # STEP 1: Load and Split the Dataset
    # -------------------------------------------------------------------------
    iris = load_iris()
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n[Dataset Summary]")
    print(f"Training Samples: {X_train.shape[0]} | Test Samples: {X_test.shape[0]}")
    print(f"Raw Sample 0 (Sepal L, Sepal W, Petal L, Petal W): {X_train[0]}")

    
    # =========================================================================
    # EXPERIMENT A: WITHOUT StandardScaler()
    # =========================================================================
    print("\n" + "=" * 70)
    print("  EXPERIMENT A: TRAINING DIRECTLY ON RAW FEATURES (NO SCALER)")
    print("=" * 70)

    # 1. Initialize predictor
    model_raw = LogisticRegression(random_state=42, max_iter=200)

    # 2. Fit model directly on raw X_train
    # Model learns weights (w) and intercept (b) mapping raw values directly to y
    model_raw.fit(X_train, y_train)

    # 3. Predict directly on raw X_test
    y_pred_raw = model_raw.predict(X_test)
    acc_raw = accuracy_score(y_test, y_pred_raw)

    print("\n[Without Scaler Output]")
    print(f"   Learned Weights (model_raw.coef_) :\n{model_raw.coef_}")
    print(f"   Learned Biases  (model_raw.intercept_): {model_raw.intercept_}")
    print(f"   Accuracy Score : {acc_raw * 100:.2f}%")

    
    # =========================================================================
    # EXPERIMENT B: WITH StandardScaler()
    # =========================================================================
    print("\n" + "=" * 70)
    print("  EXPERIMENT B: TRAINING WITH StandardScaler()")
    print("=" * 70)

    # Step 1: Initialize the Transformer
    scaler = StandardScaler()

    # Step 2: Fit Transformer (learn μ and σ from training set ONLY)
    scaler.fit(X_train)
    print(f"\n[1. scaler.fit(X_train)]")
    print(f"   Learned Means (μ)   : {scaler.mean_}")
    print(f"   Learned Std Devs (σ): {scaler.scale_}")

    # Step 3: Transform training and test sets using learned μ and σ
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"\n[2. scaler.transform()]")
    print(f"   Raw Training Sample 0    : {X_train[0]}")
    print(f"   Scaled Training Sample 0 : {X_train_scaled[0]}")
    

    # Step 4: Fit predictor on SCALED features
    model_scaled = LogisticRegression(random_state=42, max_iter=200)
    model_scaled.fit(X_train_scaled, y_train)

    # Step 5: Predict on SCALED test features
    y_pred_scaled = model_scaled.predict(X_test_scaled)
    acc_scaled = accuracy_score(y_test, y_pred_scaled)

    print(f"\n[3. model.fit() & predict() on Scaled Data]")
    print(f"   Learned Weights (model_scaled.coef_) :\n{model_scaled.coef_}")
    print(f"   Learned Biases  (model_scaled.intercept_): {model_scaled.intercept_}")
    print(f"   Accuracy Score : {acc_scaled * 100:.2f}%")

    
    # =========================================================================
    # KEY LESSONS FOR BEGINNERS
    # =========================================================================
    print("\n" + "=" * 70)
    print("  TEACHING SUMMARY & TAKEAWAYS FOR LEARNERS")
    print("=" * 70)
    print("  1. Does it run without a scaler? YES. Scikit-Learn estimators will accept")
    print("     raw numeric arrays directly.")
    print("  2. Why do we scale? Notice how the learned weights change!")
    print("     - Without scaling, features with large raw numbers dominate weight calculations.")
    print("     - With scaling, all features are on equal ground (Mean = 0, Variance = 1).")
    print("  3. On simple datasets (like Iris), accuracy may remain similar, but on real-world")
    print("     data with wide scales (e.g., Age 0-100 vs. Income $10,000-$500,000), unscaled")
    print("     data causes gradient descent algorithms to fail or converge poorly.")
    print("=" * 70)


if __name__ == "__main__":
    main()


"""
python 01b_scaling_vs_raw_features.py 
======================================================================
  SCIKIT-LEARN ESTIMATOR API: WITH vs. WITHOUT SCALING
======================================================================

[Dataset Summary]
Training Samples: 120 | Test Samples: 30
Raw Sample 0 (Sepal L, Sepal W, Petal L, Petal W): [4.4 2.9 1.4 0.2]

======================================================================
  EXPERIMENT A: TRAINING DIRECTLY ON RAW FEATURES (NO SCALER)
======================================================================

[Without Scaler Output]
   Learned Weights (model_raw.coef_) :
[[-5.29436687e-01  8.27141280e-01 * -2.34752644e+00 -9.93310239e-01]
 [ 5.29688457e-01 -3.04523399e-01 -1.70944887e-01 -8.55938115e-01]
 [* -2.51770671e-04 -5.22617881e-01  2.51847133e+00  1.84924835e+00]]
   Learned Biases  (model_raw.intercept_): [ 10.12564432   1.7969832  -11.92262753]
   Accuracy Score : 96.67%


NOTE : Notice the raw weights vary wildly—some are huge (-2.347, 2.518),
    While one feature's weight is essentially zero (-0.000251).
    The model is forced to compensate for raw feature magnitudes.

======================================================================
  EXPERIMENT B: TRAINING WITH StandardScaler()
======================================================================

[1. scaler.fit(X_train)]
   Learned Means (μ)   : [5.84166667 3.04833333 3.77       1.205     ]
   Learned Std Devs (σ): [0.837415   0.44665112 1.761136   0.75947899]

[2. scaler.transform()]
   Raw Training Sample 0    : [4.4 2.9 1.4 0.2]
   Scaled Training Sample 0 : [-1.72156775 -0.33210111 -1.34572231 -1.32327558]

[3. model.fit() & predict() on Scaled Data]
   Learned Weights (model_scaled.coef_) :
[[-1.08894494  1.02420763 * -1.79905609 -1.68622819]
 [ 0.53633654 -0.36048698 -0.20407418 -0.80795703]
 [ 0.5526084  -0.66372065  2.00313027  * 2.49418523]]
   Learned Biases  (model_scaled.intercept_): [-0.30558672  1.90855554 -1.60296882]
   Accuracy Score : 93.33%

NOTE : The weights are much more balanced (ranging smoothly between -1.79 and 2.49).

======================================================================
  TEACHING SUMMARY & TAKEAWAYS FOR LEARNERS
======================================================================
  1. Does it run without a scaler? YES. Scikit-Learn estimators will accept
     raw numeric arrays directly.
  2. Why do we scale? Notice how the learned weights change!
     - Without scaling, features with large raw numbers dominate weight calculations.
     - With scaling, all features are on equal ground (Mean = 0, Variance = 1).
  3. On simple datasets (like Iris), accuracy may remain similar, but on real-world
     data with wide scales (e.g., Age 0-100 vs. Income $10,000-$500,000), unscaled
     data causes gradient descent algorithms to fail or converge poorly.
======================================================================
"""    
"""
===============================================================================
Support Vector Machines (SVM) & The Kernel Trick
===============================================================================
This script demonstrates:
1. Generating non-linearly separable concentric circles (make_circles).
2. The failure of linear decision boundaries using LinearSVC.
3. The power of the RBF (Radial Basis Function) Kernel trick using SVC(kernel='rbf').
4. Comparing linear vs non-linear classification accuracy.
5. In-depth mathematical explanation of the Kernel Trick and infinite-dimensional spaces.

LinearSVC tries to draw a strictly straight line to separate the red points from blue points. 
Because Class 1 is trapped inside Class 0, a straight line cut always splits the dataset incorrectly 
(yielding ~50% accuracy/random guessing).

SVC(kernel='rbf') applies a kernel trick that project features into a higher dimension 
where a curved, circular decision boundary can wrap entirely around the inner ring 
(achieving 100% accuracy).
The `kernel="rbf"` setting (Radial Basis Function) acts like a 3D projector for your data. 
When points are trapped inside each other—like concentric circles where a straight line can't separate them—`rbf` bends 
and lifts the middle data points upward into a higher dimension. This allows the model to slice cleanly underneath 
the raised shape with a flat surface, creating a perfect circular boundary when mapped back down to 2D.
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_circles
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Generating Synthetic Non-Linear Concentric Circles Dataset")

    # -------------------------------------------------------------------------
    # NON-LINEAR DATASET MECHANICS:
    # - make_circles generates two concentric rings of data points in 2D space.
    # - Class 0 forms the outer ring, while Class 1 forms the inner ring.
    # - CRITICAL: No straight 2D line (hyperplane: w1*x1 + w2*x2 + b = 0) can ever
    #   separate the inner ring from the outer ring without massive classification error.
    # -------------------------------------------------------------------------
    X, y = make_circles(
        n_samples=600,
        factor=0.3,  # Controls ratio of inner ring radius to outer ring radius
        noise=0.10,  # Adds Gaussian noise to blur boundaries slightly
        random_state=42,
    )

    # Split into 80% Train and 20% Test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # ALWAYS scale features when training SVMs!
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Total Samples    : {X.shape[0]} (2D Cartesian Features [x1, x2])")
    print(f"Train/Test Split : {X_train.shape[0]} train / {X_test.shape[0]} test samples")
    print(f"Class Breakdown  : Class 0 (Outer Ring): {(y == 0).sum()} | Class 1 (Inner Ring): {(y == 1).sum()}")
    

    # =========================================================================
    # STEP 2: Linear SVM Classifier (LinearSVC)
    # =========================================================================
    print_section("2. Model 1: Linear Support Vector Machine (LinearSVC)")

    # CONCEPTUAL MECHANICS OF LINEAR SVC:
    # - Attempts to construct a flat linear hyperplane: f(X) = W^T * X + b
    # - Maximizes the geometric margin distance between support vectors of opposing classes.
    # - Because concentric rings require a spherical/curved boundary, a 2D line fails ,
    #   underfitting both classes badly (performing close to random guessing).
    # max_iter=2000 (Maximum Iterations)
    # The maximum number of passes the algorithm is allowed to take while adjusting its parameters to find the optimal decision boundary.

    # Solve the mathematical optimization problem in Primal form or Dual form.
    # Primal (dual=False): Solves focusing directly on features. Faster when you have more data rows than features (e.g., 10,000 samples, 10 features).
    # Dual (dual=True): Solves focusing on sample relationships. Faster when you have far more features than data rows (e.g., text data with 50,000 words/features and 1,000 samples).

    linear_svm = LinearSVC(random_state=42, max_iter=2000, dual="auto")
    linear_svm.fit(X_train_scaled, y_train)

    linear_train_acc = accuracy_score(y_train, linear_svm.predict(X_train_scaled))
    linear_test_acc = accuracy_score(y_test, linear_svm.predict(X_test_scaled))

    print(f"  LinearSVC Training Accuracy : {linear_train_acc * 100:.2f}%")
    print(f"  LinearSVC Testing Accuracy  : {linear_test_acc * 100:.2f}%  <-- Linear Failure!")
    

    # =========================================================================
    # STEP 3: Non-Linear RBF Kernel SVM (SVC(kernel='rbf'))
    # =========================================================================
    print_section("3. Model 2: Radial Basis Function Kernel SVM (SVC(kernel='rbf'))")

    """
    ===============================================================================
    HOW THE KERNEL TRICK WORKS (SIMPLE CONCEPTUAL BREAKDOWN)
    ===============================================================================

    1. Jumping to 3D Space (The Visual Idea):
      - Imagine two flat circles drawn on a piece of paper, one inside the other. 
        You cannot draw a single straight line to split them apart.
      - If you pop the inner circle upward into 3D space (like lifting a circus 
        tent), you can now slide a flat sheet of paper straight between the two 
        groups to separate them cleanly!

    2. The Kernel Trick (The Clever Shortcut):
      - Actually recalculating every single data point into higher dimensions 
        takes massive amounts of computer memory and processing time.
      - The "Kernel Trick" is a mathematical shortcut that calculates how 
        similar points are WITHOUT ever needing to transform or move the 
        data points into high dimensions first.

    3. Radial Basis Function (RBF Kernel - Measuring Similarity):
      - The RBF kernel measures how close two data points are to each other in 
        original space.
      - It treats points as landmark hills: points close to each other get high 
        similarity scores, while far-away points drop to zero similarity.

    Key Settings (Hyperparameters):
      - C (Strictness Penalty): Controls how strictly the model avoids mistakes. 
        High C tries to classify every point perfectly, while low C allows a 
        few mistakes for a smoother overall boundary.
        - Low C Value (e.g., 0.01) Allows more training errors to keep the boundary smooth, 
        - High C Value (e.g., 1000) Heavily penalizes misclassifications, forcing a complex boundary to fit every point
      
      - gamma (Reach / Influence): Controls how far a single data point's 
        influence spreads. High gamma focuses heavily on nearby points (tight 
        boundaries), while low gamma spreads influence far out (smooth boundaries).
        - Low gamma (e.g., 0.001)
        - High gamma (e.g., 10)
    """

    rbf_svm = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)
    rbf_svm.fit(X_train_scaled, y_train)

    rbf_train_acc = accuracy_score(y_train, rbf_svm.predict(X_train_scaled))
    rbf_test_acc = accuracy_score(y_test, rbf_svm.predict(X_test_scaled))

    print(f"  RBF Kernel SVC Training Accuracy : {rbf_train_acc * 100:.2f}%")
    print(f"  RBF Kernel SVC Testing Accuracy  : {rbf_test_acc * 100:.2f}%  <-- Perfect Non-Linear Separation!")
    print(f"  Number of Support Vectors Selected: {len(rbf_svm.support_)} / {len(X_train)}")
    # len(rbf_svm.support_) tells  how complex the model's decision boundary is & how much memory it uses.
    # Out of len(X_train) total training samples, the model only needed len(rbf_svm.support_) edge points (support vectors) to define the entire decision boundary.


    # =========================================================================
    # STEP 4: Comparative Summary Table
    # =========================================================================
    print_section("4. Model Architecture Comparison")

    comparison_df = pd.DataFrame(
        {
            "SVM Model Variant": ["LinearSVC (Flat Hyperplane)", "SVC (RBF Non-Linear Kernel)"],
            "Kernel Type": ["Linear (1st-Degree)", "Radial Basis Function (Gaussian)"],
            "Implicit Dimensional Space": ["2D (Original Space)", "Infinite-Dimensional (Hilbert Space)"],
            "Training Accuracy": [f"{linear_train_acc * 100:.2f}%", f"{rbf_train_acc * 100:.2f}%"],
            "Testing Accuracy": [f"{linear_test_acc * 100:.2f}%", f"{rbf_test_acc * 100:.2f}%"],
        }
    )

    print(comparison_df.to_string(index=False))

    print("\n" + "=" * 75)
    print("  KEY TAKErAWAYS FOR PRODUCTION SVMs")
    print("=" * 75)
    print("  1. LinearSVC: Fast ($O(N)$), ideal for high-dimensional sparse text .")
    print("  2. SVC(kernel='rbf'): Solves non-linear geometric tasks effortlessly via similarity scoring.")
    print("  3. Always scale features (StandardScaler) prior to fitting SVM models.")
    print("  4. Tune 'C' (overfitting vs underfitting) and 'gamma' (kernel flexibility) ")
    print("=" * 75)


if __name__ == "__main__":
    main()


"""
===========================================================================
  1. GENERATING SYNTHETIC NON-LINEAR CONCENTRIC CIRCLES DATASET
===========================================================================
Total Samples    : 600 (2D Cartesian Features [x1, x2])
Train/Test Split : 480 train / 120 test samples
Class Breakdown  : Class 0 (Outer Ring): 300 | Class 1 (Inner Ring): 300

===========================================================================
  2. MODEL 1: LINEAR SUPPORT VECTOR MACHINE (LINEARSVC)
===========================================================================
  LinearSVC Training Accuracy : 49.58%
  LinearSVC Testing Accuracy  : 48.33%  <-- Linear Failure!

===========================================================================
  3. MODEL 2: RADIAL BASIS FUNCTION KERNEL SVM (SVC(KERNEL='RBF'))
===========================================================================
  RBF Kernel SVC Training Accuracy : 100.00%
  RBF Kernel SVC Testing Accuracy  : 100.00%  <-- Perfect Non-Linear Separation!
  Number of Support Vectors Selected: 91 / 480

===========================================================================
  4. MODEL ARCHITECTURE COMPARISON
===========================================================================
          SVM Model Variant                         Kernel Type Implicit Dimensional Space Training Accuracy Testing Accuracy
LinearSVC (Flat Hyperplane)                 Linear (1st-Degree)        2D (Original Space)             49.58%           48.33%
SVC (RBF Non-Linear Kernel) Radial Basis Function (Gaussian) Infinite-Dimensional (Hilbert Space)           100.00%          100.00%

===========================================================================
  KEY TAKEAWAYS FOR PRODUCTION SVMs
===========================================================================
  1. LinearSVC: Fast (O(N)), ideal for high-dimensional sparse text (TF-IDF).
  2. SVC(kernel='rbf'): Solves non-linear geometric tasks effortlessly via similarity scoring.
  3. Always scale features (StandardScaler) prior to fitting SVM models.
  4. Tune 'C' (overfitting vs underfitting) and 'gamma' (kernel flexibility) using GridSearchCV.
==========================================================================="""    
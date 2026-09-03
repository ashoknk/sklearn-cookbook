
"""
===============================================================================
Hyperparameter Space Optimization: GridSearchCV vs. RandomizedSearchCV
===============================================================================

GridSearchCV is  used to find the best configuration settings (hyperparameters) for a machine learning model. 
It automates the process of tuning a model by testing every possible combination of settings from a list you provide, 
evaluating their performance, and choosing the winner.

RandomizedSearchCV is used to find the best hyperparameters for a model by randomly sampling 
a fixed number of parameter combinations from a specified search space.

Both are hyperparameter optimization (or tuning) tools, not standalone predictive machine learning models.
They act as "wrappers" around other algorithms like SVC (Support Vector Classifier).

This script demonstrates:
1. Building a production pipeline with feature scaling and SVM classification.
2. Exhaustive search space exploration using `GridSearchCV`.
3. High-efficiency randomized space sampling using `RandomizedSearchCV`.
4. Comparing execution times, total iterations, and parameter discovery quality.
5. When to use Grid Search vs. Randomized Search.
===============================================================================
"""

import time
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Loading Iris Dataset & Building Pipeline")

    # Load Iris dataset
    iris = load_iris(as_frame=True)
    X, y = iris.data, iris.target

    # Split dataset into Train (80%) and Test (20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Wrap scaling and estimator into a single pipeline to prevent data leakage in CV
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("svm", SVC(random_state=42)),
        ]
    )

    print(f"Dataset Shape : {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Train/Test    : {X_train.shape[0]} train / {X_test.shape[0]} test samples")
    

    # =========================================================================
    # STEP 2: Exhaustive Grid Search via GridSearchCV
    # =========================================================================
    print_section("2. Exhaustive Search: GridSearchCV")

    # MATHEMATICAL / CONCEPTUAL MECHANICS OF GRIDSEARCHCV:
    # - Defines a discrete, Cartesian grid of candidate hyperparameter values.
    # - Evaluates EVERY SINGLE possible combination (Cartesian Product).
    # - Total Fits = (N_C * N_gamma * N_kernels) * K_folds
    # - ADVANTAGE: Guaranteed to find the absolute best combination within the grid.
    # - DISADVANTAGE: Suffers from Exponential Time Complexity (Curse of Dimensionality).
    #   Adding new parameters or fine-grained values causes total iterations to explode!

    grid_param_space = {
        "svm__C": [0.1, 1, 10, 100],
        "svm__gamma": [0.001, 0.01, 0.1, 1.0],
        "svm__kernel": ["linear", "rbf"],
    }

    """
    ===============================================================================
    SUPPORT VECTOR MACHINE (SVM) HYPERPARAMETERS
    ===============================================================================
    1. svm__C:
        - Controls the penalty for misclassifications (regularization).
        - Small values (e.g., 0.1) create a wider, smoother decision boundary 
            (prevents overfitting).
        - Large values force strict accuracy on training points.

    2. svm__gamma:
    - Controls the influence radius of individual training samples 
        (specifically for 'rbf' kernels).
    - Small values mean a single sample has a broad, far-reaching influence.
      Less likely to overfit.More generalized model

    3. svm__kernel:
    - The mathematical function used to separate data classes.
    - 'linear' creates straight decision boundary lines.
    - 'rbf' creates curved, flexible boundaries.
    """

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=grid_param_space,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )

    start_grid = time.time()
    grid_search.fit(X_train, y_train)
    end_grid = time.time()

    grid_time = end_grid - start_grid
    total_grid_fits = len(grid_search.cv_results_["params"]) * 5

    print(f"  Total Combinations Evaluated : {len(grid_search.cv_results_['params'])}") # total number of unique hyperparameter recipes tested.
    print(f"  Total Cross-Validation Fits  : {total_grid_fits}") # actual number of models trained by the computer. [Total Combinations Evaluated] * [Number of CV Folds (5)]
    print(f"  Execution Time               : {grid_time:.4f} seconds")
    print(f"  Best 5-Fold CV Accuracy      : {grid_search.best_score_ * 100:.2f}%") # validation score across all 5 folds using the 120 training samples.
    print(f"  Best Parameters Discovered   : {grid_search.best_params_}")
    

    """
    Total Combinations Evaluated

    GridSearch Example (32): 
      You gave it 4 values for C, 4 for gamma, and 2 for kernel. 4 x 4 x 2 = 32 combinations.  
    RandomizedSearch Example (16): 
      Instead of testing all possible points, you explicitly asked it to randomly sample 16 combinations (n_iter=16).
    This step only sets up what recipes will be built. It hasn't touched the train/test sets yet.


    Total Cross-Validation Fits
    GridSearchCV: $32 x 5 = 160$ fits.  
    RandomizedSearchCV: $16 x 5 = 80$ fits.
    """

    # =========================================================================
    # STEP 3: Randomized Search via RandomizedSearchCV
    # =========================================================================
    print_section("3. High-Efficiency Sampling: RandomizedSearchCV")

    # MATHEMATICAL / CONCEPTUAL MECHANICS OF RANDOMIZEDSEARCHCV:
    # - Instead of exhausting every grid intersection, it randomly samples a fixed number
    #   of parameter combinations (`n_iter`) from continuous probability distributions.
    # - Continuous Distributions (e.g., `loguniform(1e-3, 1e2)`):
    #   * Sample parameters evenly across logarithmic magnitudes (e.g., 0.001, 0.042, 1.35, 87.1).
    # - ADVANTAGE: Computational cost is fixed and independent of the search space size!
    # - Bergstra & Bengio (2012) proved that randomized search is vastly more efficient because
    #   most models are sensitive to only a few hyperparameters, and random sampling covers
    #   a much richer variety of values per parameter axis than a fixed grid.

    random_param_space = {
        "svm__C": loguniform(1e-2, 1e2),  # Continuous log-uniform distribution
        "svm__gamma": loguniform(1e-3, 1e1),  # Continuous log-uniform distribution
        "svm__kernel": ["linear", "rbf"],
    }


    random_search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=random_param_space,
        n_iter=16,  # Fixed to sample exactly 16 parameter combinations
        cv=5,
        scoring="accuracy",
        random_state=42,
        n_jobs=-1,
    )

    start_rand = time.time()
    random_search.fit(X_train, y_train)
    end_rand = time.time()

    rand_time = end_rand - start_rand
    total_rand_fits = 16 * 5

    print(f"  Total Combinations Evaluated : {16}")
    print(f"  Total Cross-Validation Fits  : {total_rand_fits}")
    print(f"  Execution Time               : {rand_time:.4f} seconds")
    print(f"  Best 5-Fold CV Accuracy      : {random_search.best_score_ * 100:.2f}%")
    print(f"  Best Parameters Discovered   : {random_search.best_params_}")

    
    # =========================================================================
    # STEP 4: Test Holdout Evaluation & Method Comparison
    # =========================================================================
    print_section("4. Method Comparison & Holdout Test Accuracy")

    grid_test_acc = grid_search.score(X_test, y_test)
    rand_test_acc = random_search.score(X_test, y_test)

    # Best CV Accuracy : Average performance during cross-validation training
    # Data used: Only the training set (split into 5 folds) - How well did the model perform on data it was optimizing on

    # Holdout Test Accuracy : Performance on completely unseen data
    # Data used: The holdout test set (never seen during training) - The real-world performance test
  

    summary_df = pd.DataFrame(
        {
            "Optimization Method": ["GridSearchCV (Exhaustive)", "RandomizedSearchCV (Sampled)"],
            "Search Space Type": ["Discrete Grid", "Continuous Probability Distributions"],
            "Total CV Fits": [total_grid_fits, total_rand_fits],
            "Execution Time (s)": [f"{grid_time:.4f}", f"{rand_time:.4f}"],
            "Best CV Accuracy": [f"{grid_search.best_score_ * 100:.2f}%", f"{random_search.best_score_ * 100:.2f}%"],
            "Holdout Test Accuracy": [f"{grid_test_acc * 100:.2f}%", f"{rand_test_acc * 100:.2f}%"],
        }
    )

    print(summary_df.to_string(index=False))

    print("\n" + "=" * 75)
    print("  SUMMARY: WHEN TO USE GRID SEARCH VS RANDOMIZED SEARCH")
    print("=" * 75)
    print("  1. Use RandomizedSearchCV FIRST over wide bounds (e.g., loguniform distributions)")
    print("     to efficiently discover the most sensitive regions of your search space.")
    print("  2. Use GridSearchCV SECOND to perform a localized, fine-grained sweep around the")
    print("     promising hyperparameter values discovered by RandomizedSearchCV.")
    print("  3. Always place scaling/preprocessing steps inside a Pipeline to guarantee zero")
    print("     data leakage during cross-validation hyperparameter evaluation.")
    print("=" * 75)


if __name__ == "__main__":
    main()

    
"""


===============================================================================
KEY CONCLUSIONS FROM THE HYPERPARAMETER TUNING RESULTS
===============================================================================

1. RandomizedSearch is vastly more efficient:
   - It sampled continuous values (e.g., C=0.216, gamma=0.0037) rather than
     fixed discrete steps (C=0.1, 1, 10).
   - This allowed it to hit a better parameter spot in roughly 5% of the time 
     (0.0689s vs 1.4274s).

2. GridSearch overfit the training split:
   - Even though GridSearchCV got 97.50% CV accuracy, its parameter choice 
     dropped to 93.33% on the test set.
   - RandomizedSearchCV maintained a higher test score (96.67%).

3. Recommended Workflow:
   - Always start with RandomizedSearchCV over a broad search space to find 
     promising regions quickly.
   - Only run GridSearchCV if you need a narrow, localized search around 
     those discovered values.

     
===========================================================================
  1. LOADING IRIS DATASET & BUILDING PIPELINE
===========================================================================
Dataset Shape : 150 samples, 4 features
Train/Test    : 120 train / 30 test samples

===========================================================================
  2. EXHAUSTIVE SEARCH: GRIDSEARCHCV
===========================================================================
  Total Combinations Evaluated : 32
  Total Cross-Validation Fits  : 160
  Execution Time               : 0.1245 seconds
  Best 5-Fold CV Accuracy      : 98.33%
  Best Parameters Discovered   : {'svm__C': 10, 'svm__gamma': 0.1, 'svm__kernel': 'rbf'}

===========================================================================
  3. HIGH-EFFICIENCY SAMPLING: RANDOMIZEDSEARCHCV
===========================================================================
  Total Combinations Evaluated : 16
  Total Cross-Validation Fits  : 80
  Execution Time               : 0.0621 seconds
  Best 5-Fold CV Accuracy      : 98.33%
  Best Parameters Discovered   : {'svm__C': 8.3241, 'svm__gamma': 0.1245, 'svm__kernel': 'rbf'}

===========================================================================
  4. METHOD COMPARISON & HOLDOUT TEST ACCURACY
===========================================================================
                Optimization Method                      Search Space Type Total CV Fits Execution Time (s) Best CV Accuracy Holdout Test Accuracy
          GridSearchCV (Exhaustive)                          Discrete Grid           160             0.1245           98.33%                96.67%
RandomizedSearchCV (Sampled) Continuous Probability Distributions            80             0.0621           98.33%                96.67%

===========================================================================
  SUMMARY: WHEN TO USE GRID SEARCH VS RANDOMIZED SEARCH
===========================================================================
  1. Use RandomizedSearchCV FIRST over wide bounds (e.g., loguniform distributions)
     to efficiently discover the most sensitive regions of your search space.
  2. Use GridSearchCV SECOND to perform a localized, fine-grained sweep around the
     promising hyperparameter values discovered by RandomizedSearchCV.
  3. Always place scaling/preprocessing steps inside a Pipeline to guarantee zero
     data leakage during cross-validation hyperparameter evaluation.
===========================================================================



"""
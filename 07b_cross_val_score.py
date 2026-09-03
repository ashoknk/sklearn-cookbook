"""
===============================================================================
`cross_val_score` automatically evaluates a machine learning model by splitting 
data into cv equal parts (folds) to test how well it generalizes.

It trains the model on cv-1 folds and tests it on the remaining fold, repeating 
this process cv times so every fold gets a turn as the test set.

It returns an array of scores (one for each fold) along with their average 
and standard deviation.

This prevents getting tricked by a single "lucky" or "unlucky" train-test split, 
giving a far more reliable measure of real-world performance.

Evaluate Logistic Regression on two Scikit-Learn datasets:
1. Iris (Multiclass Classification - 3 classes)
2. Breast Cancer (Binary Classification - 2 classes)

1. Load dataset features (X) and target labels (y).
2. Scale features with StandardScaler to ensure model convergence.
3. Apply 5-Fold Cross-Validation (cross_val_score) to measure stability.
4. Perform a 80/20 train-test split, fit the model, and calculate accuracy.
===============================================================================
"""

from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler


def run_pipeline(dataset_name, data_loader):
    print(f"=== Dataset: {dataset_name} ===")

    # 1. Load Data
    data = data_loader()
    X, y = data.data, data.target

    # 2. Feature Scaling (Recommended for Logistic Regression convergence)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Initialize Model
    model = LogisticRegression(random_state=42)

    # 4. Cross-Validation Score
    cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring="accuracy")
    print(f"5-Fold CV Scores: {cv_scores}")
    print(f"Mean CV Accuracy: {cv_scores.mean():.4f}")
    print(f"CV Std Deviation: {cv_scores.std():.4f}")

    # 5. Single Train-Test Split Score
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    single_split_acc = accuracy_score(y_test, y_pred)
    print(f"Single Split Accuracy: {single_split_acc:.4f}\n")


# Run for Iris (Multiclass)
run_pipeline("Iris", load_iris)

# Run for Breast Cancer (Binary)
run_pipeline("Breast Cancer", load_breast_cancer)

"""
1. Iris Dataset Results
   5-Fold CV Scores: [0.9667, 1.0000, 0.9333, 0.9000, 1.0000]
   - What it means: The model got 96.6% on exam #1, 100% on exam #2, 93.3% on exam #3, 90% on exam #4, and 100% on exam #5.

   Mean CV Accuracy: 0.9600 (96.0%)
   - What it means: On average across all 5 tests, your model correctly predicted the flower type 96% of the time.

   CV Std Deviation: 0.0389 (~3.9%)
   - What it means: This measures bounce/variation. Scores stayed within roughly 3.9% of the average, meaning performance is stable.

   Single Split Accuracy: 1.0000 (100%)
   - What it means: When tested on just one random 20% chunk of data, it got every single prediction right.

   Verdict: GREAT SCORE
   - Why: 96% average accuracy is very high.
   - Key Lesson: The Single Split Score (100%) makes the model look perfect, but the CV score (96%) gives a more realistic picture. 100% was just a lucky split!

2. Breast Cancer Dataset Results
   5-Fold CV Scores: [0.9825, 0.9825, 0.9737, 0.9737, 0.9912]
   - What it means: Across 5 separate tests, the model scored between 97.3% and 99.1%.

   Mean CV Accuracy: 0.9807 (98.07%)
   - What it means: The model gets the diagnosis right 98% of the time on unseen data.

   CV Std Deviation: 0.0065 (~0.65%)
   - What it means: Extremely small variation. The model gets almost the exact same score no matter how you split the data.

   Single Split Accuracy: 0.9737 (97.37%)
   - What it means: On one specific test set, it got 97.37% accuracy.
"""
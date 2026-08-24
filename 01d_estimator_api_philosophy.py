"""
===============================================================================
Scikit-Learn Estimator API Philosophy Demo
===============================================================================
This script demonstrates the three core pillars of the Scikit-Learn API:
1. .fit()      -> Learns parameters/patterns from training data.
2. .transform()-> Modifies or scales data using previously learned parameters.
3. .predict()  -> Generates target label predictions on new/unseen features.

We start with some data load() --> some model() --> train_test_split() -->
===============================================================================
"""

# Import the Iris dataset loader
from sklearn.datasets import load_iris

# Import data splitting utility
from sklearn.model_selection import train_test_split

# Import a Transformer (Scales features)
from sklearn.preprocessing import StandardScaler

# Import an Estimator/Predictor (Classifies targets)
from sklearn.linear_model import LogisticRegression

# Import evaluation metric
from sklearn.metrics import accuracy_score
import numpy as np


def main():
    print("=" * 60)
    print("  SCIKIT-LEARN ESTIMATOR API DEMONSTRATION")
    print("=" * 60)

    # -------------------------------------------------------------------------
    # STEP 1: Load and Prepare the Dataset
    # -------------------------------------------------------------------------
    # Load feature matrix (X) and target vector (y)
    iris = load_iris()
    X = iris.data  # Continuous features (sepal/petal dimensions)
    y = iris.target  # Class labels (0: Setosa, 1: Versicolor, 2: Virginica)

    # Split into 80% Training set and 20% Testing set
    # - stratify=y ensures target class proportions remain identical in train & test
    # - random_state=42 guarantees reproducibility
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Total Dataset Size: X_train.shape[0] + X_test.shape[0] = 120 + 30 = 150 samples
    # Feature Count (X): X_train.shape[1] = 4 features (sepal length, sepal width, petal length, petal width)
    # Target Array Shape (y): The targets are 1-dimensional arrays with 150 labels: (120 training & 30 testing).
    print("\n[Dataset Shapes] X ", {X_train.shape, X_test.shape})
    print("\n[Dataset Shapes] y ", {y_train.shape, y_test.shape})
    
    # shape returns a tuple (rows, columns) representing the number of training samples and the number of features.
    print(f"\n[Data Split Completed]")
    print(f"Training Samples: {X_train.shape[0]} | Testing Samples: {X_test.shape[0]}")
    print(f"Total Features: {X_train.shape[1]}")
    print(f"Target Classes: {len(np.unique(y))}")
    # 0: Corresponds to the species setosa.
    # 1: Corresponds to the species versicolor.
    # 2: Corresponds to the species virginica.
    for i, class_name in enumerate(iris.target_names):
        print(f"Class {i}: {class_name}")
    
    
    
    # =========================================================================
    # PILLAR 1 & 2: TRANSFORMERS (.fit() and .transform())
    # =========================================================================
    print("\n" + "-" * 60)
    print("  PILLAR 1 & 2: TRANSFORMER MECHANICS (StandardScaler)")
    print("-" * 60)

    # Initialize the scaler transformer object to standardize numerical features in a dataset
    """Machine learning algorithms struggle when different features have vastly different numerical ranges. 
       ex.if your dataset features include Age (ranging from 0 to 100) 
       and Annual Income (ranging from $20,000 to $500,000), 
       a model might mistakenly assume income is more important simply because the numbers are much larger.
       StandardScaler solves this by putting all features onto the exact same mathematical scale.
       The scaler needs to calculate (μ) & (σ) first so it can adjust every feature onto a standardized scale where mean = 0 & variance = 1
       """
    scaler = StandardScaler()

    # -------------------------------------------------------------------------
    # CALL 1: scaler.fit(X_train)
    # -------------------------------------------------------------------------
    # MATHEMATICAL / CONCEPTUAL MECHANICS:
    # - .fit() ONLY learns state parameters from the provided data; it produces NO transformed data.
    #   learns how to clean and scale the features
    # - For StandardScaler, .fit() calculates Feature statistics— the empirical MEAN (μ) and STANDARD DEVIATION (σ)
    #   for each of the 4 features (each column) across the 120 training rows.
    # - These calculated values are saved internally as trailing-underscore attributes:
    #   scaler.mean_ and scaler.scale_ (or scaler.var_).
    # - CRITICAL: We NEVER call .fit() on test data (X_test) to avoid "data leakage"
    #   (letting future info influence our data processing rules).
    #   Machine learning model must be treated like a student taking a final exam: it cannot look at the answers
    # -------------------------------------------------------------------------
    scaler.fit(X_train)

    print("\n[1. scaler.fit(X_train)] Executed.")
    print(f"   Learned Feature Means (μ)  : {scaler.mean_}")
    print(f"   Learned Feature Std Devs (σ): {scaler.scale_}")

    
    # -------------------------------------------------------------------------
    # CALL 2: scaler.transform(X_train)
    # -------------------------------------------------------------------------
    # MATHEMATICAL / CONCEPTUAL MECHANICS:
    # - .transform() applies the learned transformation logic to the given dataset.
    # - Formula executed per feature value x:  z = (x - μ) / σ (where x is Raw feature value).
    # - It subtracts the saved mean (μ) and divides by the saved standard deviation (σ).
    # - Output: A NEW NumPy array where features have Mean = 0 and Variance = 1.
    # - (Note: scaler.fit_transform(X_train) combines both steps efficiently in memory).
    # -------------------------------------------------------------------------
    X_train_scaled = scaler.transform(X_train)

    print("\n[2. scaler.transform(X_train)] Executed.")
    print(f"   Raw Training Sample 0    : {X_train[0]}")
    print(f"   Scaled Training Sample 0 : {X_train_scaled[0]}")
    

    # -------------------------------------------------------------------------
    # CALL 3: scaler.transform(X_test)
    # -------------------------------------------------------------------------
    # MATHEMATICAL / CONCEPTUAL MECHANICS:
    # - Here, we transform the UNSEEN test data using the TRAINING parameters (μ and σ)
    #   learned during scaler.fit(X_train).
    # - We DO NOT re-calculate μ and σ for X_test.
    # -------------------------------------------------------------------------
    X_test_scaled = scaler.transform(X_test)

    print("\n[3. scaler.transform(X_test)] Executed.")
    print(f"   Raw Test Sample 0        : {X_test[0]}")
    print(f"   Scaled Test Sample 0     : {X_test_scaled[0]}")

    
    # =========================================================================
    # PILLAR 3: PREDICTORS / ESTIMATORS (.fit() and .predict())
    # =========================================================================
    print("\n" + "-" * 60)
    print("  PILLAR 3: PREDICTOR MECHANICS (LogisticRegression)")
    print("-" * 60)

    # Initialize the predictor/classifier estimator
    model = LogisticRegression(random_state=42)

    # -------------------------------------------------------------------------
    # CALL 4: model.fit(X_train_scaled, y_train)
    # -------------------------------------------------------------------------
    # MATHEMATICAL / CONCEPTUAL MECHANICS:
    # - Unlike the transformer's .fit(), a predictor's .fit() takes BOTH features (X)
    #   and target labels (y).
    # - CONCEPTUAL: It optimizes mathematical parameters (weights/coefficients 'w' and bias 'b')
    #   to map input features to output targets.
    # - MATHEMATICAL: For Logistic Regression, it uses numerical optimization (e.g., L-BFGS algorithm)
    #   to minimize the Cross-Entropy Loss function across all training instances.
    # - Learned decision boundaries are stored in trailing-underscore attributes:
    #   model.coef_ (weight matrix) and model.intercept_ (bias terms).
    # -------------------------------------------------------------------------
    model.fit(X_train_scaled, y_train)

    print("\n[4. model.fit(X_train_scaled, y_train)] Executed.")
    print(f"   Learned Model Coefficients (Weights):\n{model.coef_}")
    print(f"   Learned Model Intercepts (Biases)  : {model.intercept_}")

    # exit()  # Exit after displaying dataset shapes for clarity
    # -------------------------------------------------------------------------
    # CALL 5: model.predict(X_test_scaled)
    # -------------------------------------------------------------------------
    # MATHEMATICAL / CONCEPTUAL MECHANICS:
    # - .predict() takes ONLY features (X) and generates target predictions (y_pred).
    # - MATHEMATICAL: For each sample in X_test_scaled, it calculates linear score z = (X · w^T) + b,
    #   passes z through the Softmax function to obtain class probabilities, and picks the class
    #   label with the highest probability.
    # - Output: A 1D NumPy array of predicted target integers (0, 1, or 2).
    # -------------------------------------------------------------------------
    y_pred = model.predict(X_test_scaled)

    print("\n[5. model.predict(X_test_scaled)] Executed.")
    print(f"   First 5 True Test Labels (y_test) : {y_test[:5]}")
    print(f"   First 5 Predicted Labels (y_pred) : {y_pred[:5]}")
    # NOTE print more if you want to see more predictions
    # -------------------------------------------------------------------------
    # EVALUATION
    # -------------------------------------------------------------------------
    accuracy = accuracy_score(y_test, y_pred)
    print("\n" + "=" * 60)
    print(f"  MODEL PERFORMANCE -> Accuracy: {accuracy * 100:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
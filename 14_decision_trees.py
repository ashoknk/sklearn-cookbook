"""
===============================================================================
Non-Linear Flowchart Logic: Decision Trees & Information Gain Mechanics
===============================================================================

A Decision Tree is a machine learning algorithm that makes predictions by asking 
a series of simple yes-or-no questions about the data, structured like an 
upside-down flowchart

It classifies data by starting at the top (the root node) and asking a question 
about a feature. Depending on the answer, the data moves down the left 
or right branch to another question. This step-by-step filtering continues 
until the data reaches a final decision point at the bottom (a leaf node), 
which gives the final predicted class

In the Wine dataset, the algorithm evaluates features like proline, flavanoids, 
and color intensity at each node to find the optimal split threshold that 
best separates the wine types (e.g., proline <= 755.00) until the wine sample 
lands in a pure leaf node assigned to its correct wine cultivar.  

This script demonstrates:
1. Training a DecisionTreeClassifier on the Wine dataset.
2. Generating a text-based ASCII visualization of the tree's internal branching logic using `export_text`.
3. Mathematical mechanics of splitting: Gini Impurity and Information Gain (Entropy Reduction).
4. Controlling tree depth (`max_depth`, `min_samples_split`) to halt early overfitting.
===============================================================================
"""

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Loading Wine Dataset & Preparing Train/Test Splits")

    # Load Wine dataset (Multi-class classification: 3 wine cultivars)
    wine = load_wine(as_frame=True)
    X = wine.data
    y = wine.target

    # Split into 75% Train and 25% Test sets using stratification
    # Note: Decision Trees are SCALE-INVARIANT! Scaling features (StandardScaler) is optional
    # because tree splits evaluate monotone feature inequalities (X_j <= threshold) independently.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    print(f"Dataset Features : {X.shape[1]} features")
    print(f"Train/Test Split : {X_train.shape[0]} train / {X_test.shape[0]} test samples")
    print(f"Target Classes   : {wine.target_names.tolist()}")
    

    # =========================================================================
    # STEP 2: The Overfitting Problem: Unconstrained Decision Tree
    # =========================================================================
    print_section("2. Model 1: Fully Grown Unconstrained Decision Tree (max_depth=None)")

    # MATHEMATICAL & CONCEPTUAL MECHANICS OF DECISION TREES:
    # 1. Structural Branching:
    #    - A Decision Tree partitions feature space into orthogonal axis-aligned rectangles.
    #    - At each node, it evaluates all available features X_j and all possible split values 't'.
    #
    # 2. Split Criteria (Gini Impurity vs. Entropy):
    #    - Gini Impurity: G = 1 - sum( p_i^2 ), where p_i is probability of class i in the node.
    #      * G = 0.0 -> Pure node (all samples belong to 1 class).
    #      * G = 0.667 -> Maximum impurity for 3 equally balanced classes.
    #    - Information Gain: IG = Impurity(Parent) - [ (N_left/N_parent)*Impurity(Left) + (N_right/N_parent)*Impurity(Right) ]
    #    - The tree algorithm selects the feature and threshold that MAXIMIZE Information Gain at each node!
    #
    # 3. Why Fully Grown Trees Overfit:
    #    - If unconstrained (`max_depth=None`), the tree keeps splitting until EVERY leaf node is 100% pure (Gini=0).
    #    - It memorizes individual outlier data points, creating a massive, complex tree with high variance.
    #    - Primary RiskHigh Overfitting (memorization). Use Case:Learning baseline performance
    
    # criterion="gini" tells the decision tree how to evaluate and choose the best questions to ask at each step.
    # The main alternative to criterion="gini" is criterion="entropy". 
    # Both attempt to measure group messiness and usually produce very similar trees. 
    # However, gini is the default because it requires less computational (typically 2-3x faster) effort.  
    # (simple arithmetic vs. logarithmic calculations used in entropy), making tree training much faster on larger datasets.

    #No args. Overfitting Risk. Tree grows until leaves are 100% pure
    unconstrained_tree = DecisionTreeClassifier(criterion="gini", random_state=42)
    unconstrained_tree.fit(X_train, y_train)

    train_acc_full = accuracy_score(y_train, unconstrained_tree.predict(X_train))
    test_acc_full = accuracy_score(y_test, unconstrained_tree.predict(X_test))

    print(f"  Unconstrained Tree Depth         : {unconstrained_tree.get_depth()}")
    print(f"  Total Leaf Nodes Generated       : {unconstrained_tree.get_n_leaves()}")
    print(f"  Training Accuracy                : {train_acc_full * 100:.2f}%  (Memorized!)")
    print(f"  Testing Accuracy                 : {test_acc_full * 100:.2f}%")
    

    # =========================================================================
    # STEP 3: Pruning & Halting Growth (Regularized Decision Tree)
    # =========================================================================
    print_section("3. Model 2: Regularized Decision Tree (max_depth=3, min_samples_split=5)")

    # CONCEPTUAL MECHANICS OF PRE-PRUNING (REGULARIZATION):
    # To prevent trees from overfitting noise, we restrict tree growth using hyperparameters:
    # - `max_depth`: Limits maximum vertical distance ( how many levels deep) from root to leaf node.
    # - `min_samples_split`: Minimum number of samples required at an internal node to perform a split.
    # - `min_samples_leaf`: Minimum number of samples required to exist at a leaf node.
    # - Primary Risk : Underfitting (if pruned too harshly). Use Case: Production / real-world deployment 
    
    max_depth=3
    min_samples_leaf=2
    pruned_tree = DecisionTreeClassifier(
        criterion="gini",
        max_depth=3,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
    )
    pruned_tree.fit(X_train, y_train)

    train_acc_pruned = accuracy_score(y_train, pruned_tree.predict(X_train))
    test_acc_pruned = accuracy_score(y_test, pruned_tree.predict(X_test))

    print(f"  Pruned Tree Depth                : {pruned_tree.get_depth()} max {max_depth}")
    print(f"  Total Leaf Nodes Generated       : {pruned_tree.get_n_leaves()} min_samples_split {min_samples_leaf}")
    print(f"  Training Accuracy                : {train_acc_pruned * 100:.2f}%")
    print(f"  Testing Accuracy                 : {test_acc_pruned * 100:.2f}%  (Improved Generalization!)")

    # =========================================================================
    # STEP 4: Print Text-Based Branching Logic to Console
    # =========================================================================
    print_section("4. ASCII Structural Branching Representation (pruned_tree)")

    # export_text prints the decision rules directly to the CLI terminal
    tree_rules = export_text(
        pruned_tree, feature_names=list(X.columns), show_weights=True
    )

    print(tree_rules)

    # =========================================================================
    # STEP 5: Feature Importances Analysis
    # =========================================================================
    print_section("5. Feature Importances (Gini Importance / Mean Decrease Impurity)")

    # Tree feature importances are computed as the total normalized reduction of Gini Impurity
    # brought by that feature across all nodes where it was used to split data.
    # Most important feature --->Moderately important ---> Minor feature
    importances = pd.DataFrame(
        {"Feature": X.columns, "Importance": pruned_tree.feature_importances_}
    ).sort_values(by="Importance", ascending=False)

    print(importances[importances["Importance"] > 0].to_string(index=False))

    print("\n" + "=" * 75)
    print("  SUMMARY FOR DECISION TREES")
    print("=" * 75)
    print("  1. Scale Invariance: Decision trees do NOT require feature scaling (StandardScaler).")
    print("  2. Interpretability: Decision logic can be extracted as explicit IF-THEN rules.")
    print("  3. Overfitting Risk: Always restrict tree growth (`max_depth`, `min_samples_leaf`)")
    print("     or ensemble multiple trees together (Random Forests / Gradient Boosting).")
    print("=" * 75)


if __name__ == "__main__":
    main()

"""
===========================================================================
  1. LOADING WINE DATASET & PREPARING TRAIN/TEST SPLITS
===========================================================================
Dataset Features : 13 features
Train/Test Split : 133 train / 45 test samples
Target Classes   : ['class_0', 'class_1', 'class_2']

===========================================================================
  2. MODEL 1: FULLY GROWN UNCONSTRAINED DECISION TREE (MAX_DEPTH=NONE)
===========================================================================
  Unconstrained Tree Depth         : 5
  Total Leaf Nodes Generated       : 7
  Training Accuracy                : 100.00%  (Memorized!)
  Testing Accuracy                 : 88.89%

===========================================================================
  3. MODEL 2: REGULARIZED DECISION TREE (MAX_DEPTH=3, MIN_SAMPLES_SPLIT=5)
===========================================================================
  Pruned Tree Depth                : 3
  Total Leaf Nodes Generated       : 6
  Training Accuracy                : 98.50%
  Testing Accuracy                 : 93.33%  (Improved Generalization!)

===========================================================================
  4. ASCII STRUCTURAL BRANCHING REPRESENTATION (PRUNED_TREE)
===========================================================================
|--- proline <= 755.00
|   |--- flavanoids <= 1.58
|   |   |--- od280/od315_of_diluted_wines <= 2.37
|   |   |   |--- weights: [0.00, 0.00, 16.00] class: 2
|   |   |--- od280/od315_of_diluted_wines >  2.37
|   |   |   |--- weights: [0.00, 3.00, 0.00] class: 1
|   |--- flavanoids >  1.58
|   |   |--- color_intensity <= 3.82
|   |   |   |--- weights: [0.00, 31.00, 0.00] class: 1
|   |   |--- color_intensity >  3.82
|   |   |   |--- weights: [2.00, 18.00, 0.00] class: 1
|--- proline >  755.00
|   |--- flavanoids <= 2.17
|   |   |--- weights: [0.00, 0.00, 22.00] class: 2
|   |--- flavanoids >  2.17
|   |   |--- weights: [41.00, 0.00, 0.00] class: 0

===========================================================================
  5. FEATURE IMPORTANCES (GINI IMPORTANCE / MEAN DECREASE IMPURITY)
===========================================================================
                          Feature  Importance
                          proline    0.428318
                       flavanoids    0.413725
                  color_intensity    0.104432
od280/od315_of_diluted_wines    0.053526

===========================================================================
  SUMMARY FOR DECISION TREES
===========================================================================
  1. Scale Invariance: Decision trees do NOT require feature scaling (StandardScaler).
  2. Interpretability: Decision logic can be extracted as explicit IF-THEN rules.
  3. Overfitting Risk: Always restrict tree growth (`max_depth`, `min_samples_leaf`)
     or ensemble multiple trees together (Random Forests / Gradient Boosting).
==========================================================================="""    
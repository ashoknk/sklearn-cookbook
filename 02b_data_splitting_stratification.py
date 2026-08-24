"""
===============================================================================
Scikit-Learn Data Splitting Mechanics: Random States & Stratification
===============================================================================
This script demonstrates:
1. Generating a synthetic imbalanced binary classification dataset.
2. The risk of standard train_test_split on imbalanced data (data skew/leak).
3. The importance of the `stratify` parameter to maintain class proportions.
4. How `random_state` controls pseudo-random seed determinism for reproducibility.
===============================================================================
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


def get_class_distribution(y_array: np.ndarray) -> tuple[dict, dict]:
    """Helper function to calculate absolute counts and percentage proportions

    of class labels in a given target array (y).
    Converts class labels and their counts into two easy-to-read dictionaries.
    """
    total_samples = len(y_array)
    # np.unique() returns NumPy values, so both the class labels & counts are np.int64:
    unique_classes, counts = np.unique(y_array, return_counts=True)

    # zip() pairs the two lists together, ex. [(0, 897), (1, 103)]
    # and dict() converts the pairs into a dictionary ex. {0: 897, 1: 103}.
    counts_dict = dict(zip(unique_classes, counts))
    # loops through each class and calculates its percentage of the total
    i=0
    percentages_dict = {
        cls: f"{(count / total_samples) * 100:.2f}%"
        for cls, count in counts_dict.items()
    }

    # NOTE Just for testing and debugging, printing the intermediate values
    # print(f"   total_samples  : {total_samples}")
    # print(f"   unique_classes   : {unique_classes}")
    # print(f"   counts   : {counts}")
    # print(f"   counts_dict  : {counts_dict}")
    # print(f"   number of items: {len(counts_dict.items())}")
    # print(f"   counts_dict.items()  : {counts_dict.items()}")
    # print(f"   percentages_dict   : {percentages_dict}") 

    return counts_dict, percentages_dict


def main():
    print("=" * 70)
    print("  SCIKIT-LEARN: DATA SPLITTING & STRATIFICATION DEMONSTRATION")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # STEP 1: Generate an Imbalanced Synthetic Dataset
    # -------------------------------------------------------------------------
    # - n_samples=1000: Total number of generated rows.
    # - weights=[0.90, 0.10]: Forces an explicit 90% Class 0 to 10% Class 1 split.
    # - random_state=42: Fixes the pseudo-random number generator seed.
    #   * CONCEPT: Pseudorandom generators produce sequences based on initial seeds.
    #   * Specifying `random_state` ensures that running this script on any computer
    #     produces the EXACT same synthetic dataset, enabling reproducibility.
    # -------------------------------------------------------------------------
    X, y = make_classification(
        n_samples=500,
        n_features=5,
        n_informative=3,
        n_redundant=0,
        weights=[0.90, 0.10],
        random_state=42,
    )

    orig_counts, orig_pcts = get_class_distribution(y)
    print("\n[Original Complete Dataset]")
    print(f"   Total Samples : {len(y)}")
    print(f"   Class Counts  : {orig_counts}")
    print(f"   Class Ratios  : {orig_pcts}")
    

    # =========================================================================
    # SCENARIO 1: Standard Splitting WITHOUT Stratification
    # =========================================================================
    # - Here, train_test_split randomly samples 20% of the indices for the test set.
    # - Without explicit instructions, pure random sampling from an imbalanced dataset
    #   can introduce distribution drift—where the test set receives a higher or lower
    #   concentration of the minority class purely by chance.
    # -------------------------------------------------------------------------
    X_train_unstrat, X_test_unstrat, y_train_unstrat, y_test_unstrat = (
        train_test_split(
            X,
            y,
            test_size=0.20,  # 80% Train (800 rows), 20% Test (200 rows)
            random_state=42,  # Fixed seed, but sampling is unguided by labels
            stratify=None,  # NO STRATIFICATION APPLIED
        )
    )

    train_counts_unstrat, train_pcts_unstrat = get_class_distribution(
        y_train_unstrat
    )
    test_counts_unstrat, test_pcts_unstrat = get_class_distribution(
        y_test_unstrat
    )

    print("\n" + "-" * 70)
    print("  SCENARIO 1: Splitting WITHOUT Stratification (stratify=None)")
    print("-" * 70)
    print(
        f"   Train Set ({len(y_train_unstrat)} samples) -> Counts: {train_counts_unstrat} | Ratios: {train_pcts_unstrat}"
    )
    print(
        f"   Test Set  ({len(y_test_unstrat)} samples) -> Counts: {test_counts_unstrat}  | Ratios: {test_pcts_unstrat}"
    )

    # exit(0)  # Exit early to focus on Scenario 1 results before moving to Scenario 2
    # =========================================================================
    # SCENARIO 2: Splitting WITH Stratification (stratify=y)
    # =========================================================================
    # - CONCEPTUAL MECHANICS OF STRATIFICATION:
    #   * `stratify=y` instructs Scikit-Learn to perform Stratified Random Sampling.
    #   * It splits the dataset into distinct subgroups (strata) based on the target `y`.
    #   * It then independently samples `test_size=0.20` from Class 0 AND 20% from Class 1.
    #
    # - WHY THIS IS VITAL FOR PRODUCTION MODELS:
    #   1. Prevents "Test Set Starvation": If minority samples are rare (e.g., fraud or disease),
    #      pure chance could leave the test set with almost zero positive cases.
    #   2. Honest Evaluation: Evaluates performance against the true class distribution
    #      the model will experience in production.
    #   3. Reproducible Metrics: Ensures cross-validation or train/test splits don't exhibit
    #      high metric variance due to changing class distributions.
    # -------------------------------------------------------------------------
    X_train_strat, X_test_strat, y_train_strat, y_test_strat = train_test_split(
        X,
        y,
        test_size=0.20,  # 80% Train (800 rows), 20% Test (200 rows)
        random_state=42,  # Ensures repeatable shuffled outputs
        stratify=y,  # STRATIFICATION ENFORCED ON TARGET LABELS
    )

    train_counts_strat, train_pcts_strat = get_class_distribution(y_train_strat)
    test_counts_strat, test_pcts_strat = get_class_distribution(y_test_strat)

    print("\n" + "-" * 70)
    print("  SCENARIO 2: Splitting WITH Stratification (stratify=y)")
    print("-" * 70)
    print(
        f"   Train Set ({len(y_train_strat)} samples) -> Counts: {train_counts_strat} | Ratios: {train_pcts_strat}"
    )
    print(
        f"   Test Set  ({len(y_test_strat)} samples) -> Counts: {test_counts_strat}  | Ratios: {test_pcts_strat}"
    )

    # You should interpret this by comparing the Train Set vs. Test Set within each scenario.
    # The entire purpose of stratification is to ensure the Test Set matches the Train Set (and original data)
    #  in class distribution.
    print("\n" + "=" * 70)
    print("  SUMMARY CONCLUSION")
    print("=" * 70)
    print(
        "  - Scenario 1 suffered from class ratio variance between train and test splits."
    )
    print(
        "  - Scenario 2 preserved the ~90%/10% ratio identically across both subsets."
    )
    print("=" * 70)


if __name__ == "__main__":
    main()


"""
======================================================================
  SCIKIT-LEARN: DATA SPLITTING & STRATIFICATION DEMONSTRATION
======================================================================

[Original Complete Dataset]
   Total Samples : 1000
   Class Counts  : {0: 897, 1: 103}
   Class Ratios  : {0: '89.70%', 1: '10.30%'}

----------------------------------------------------------------------
  SCENARIO 1: Splitting WITHOUT Stratification (stratify=None)
----------------------------------------------------------------------
   Train Set (800 samples) -> Counts: {0: 722, 1: 78} | Ratios: {0: '90.25%', 1: '9.75%'}
   Test Set  (200 samples) -> Counts: {0: 175, 1: 25}  | Ratios: {0: '87.50%', 1: '12.50%'}

----------------------------------------------------------------------
  SCENARIO 2: Splitting WITH Stratification (stratify=y)
----------------------------------------------------------------------
   Train Set (800 samples) -> Counts: {0: 717, 1: 83} | Ratios: {0: '89.62%', 1: '10.38%'}
   Test Set  (200 samples) -> Counts: {0: 180, 1: 20}  | Ratios: {0: '90.00%', 1: '10.00%'}

======================================================================
  SUMMARY CONCLUSION
======================================================================
  - Scenario 1 suffered from class ratio variance between train and test splits.
  - Scenario 2 preserved the ~90%/10% ratio identically across both subsets.
======================================================================"""    
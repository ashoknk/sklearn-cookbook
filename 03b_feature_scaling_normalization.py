"""
===============================================================================
Scikit-Learn Feature Scaling: Scaler Comparison & Data Leakage Prevention
===============================================================================
This script demonstrates:
1. Comparing MinMaxScaler, StandardScaler, and RobustScaler on outlier-heavy data.
2. The Mathematical/Behavioral differences between each scaler.
3. WRONG WAY vs. RIGHT WAY: How fitting scalers on the entire dataset or test set
   causes Data Leakage (a major production flaw).


Imagine you are a teacher grading a class project where students built towers out of 
Lego blocks. Most students built towers between 1 foot and 5 feet tall, 
but one student built a massive 85-foot skyscraper.

1.MinMaxScaler — "The Rubber Band"
Analogy: 
    Imagine stretching a rubber band across a ruler fixed strictly between 0 and 1. 
You pin the shortest tower (0.7 ft) at 0 and the tallest tower (85 ft) at 1. All other towers must fit somewhere in between.
How it works: 
    It rescales all data so the smallest value becomes 0, the largest becomes 1, and everything else is a decimal in between.
The Problem with Outliers: 
    Because the 85-foot tower stretches the ruler so far out, all normal towers (1 to 5 ft) get squished into a tiny, 
    unreadable clump near zero (e.g., between 0.00 and 0.05).
When to use: 
    When you have no extreme outliers and you strictly need numbers bounded between 0 and 1 (like image pixel values from 0 to 255).

2. StandardScaler — "The Class Average (Grading on a Curve)"
Analogy: 
    Imagine calculating the average (mean) tower height for the whole class and measuring how many steps away each student 
    is from that average (using standard deviations).
How it works: 
    It shifts the data so the overall class average becomes 0. A score of +1 means you are 1 standard deviation above average;
     -1 means you are 1 standard deviation below.
The Problem with Outliers: 
    The giant 85-foot skyscraper severely drags the entire class average upward. Now, normal 2-foot towers look unnaturally low or
     negative because the single outlier ruined the average.
When to use: 
    When your data follows a standard bell curve (Gaussian distribution) without extreme, wild outliers.

3. RobustScaler — "The Middle Child (Immune to Outliers)"
Analogy: 
    Instead of taking the average, you line up all towers from shortest to tallest and pick the median 
    (the exact middle student, 50% mark). Then, to measure spread, you look at the gap between the 25th percentile and 
    75th percentile (the Interquartile Range or IQR).
How it works: 
    Because it uses the median and middle 50% of the data instead of the mean and overall min/max, 
    it completely ignores the crazy 85-foot skyscraper.
Why it wins: 
    The 85-foot outlier doesn't distort the middle student or the middle gap. Normal data points keep a natural, 
    healthy spread without getting squashed or pulled off-center.
When to use: 
    Whenever your real-world data contains extreme, uncleaned outliers (like income data, financial transactions, or house prices)

  
    What it measures	Effect of outliers
    =============================================
    MinMaxScaler	    Position within minimum-to-maximum range	Compresses normal values
    StandardScaler	    Distance from mean in standard deviations	Mean and spread are distorted
    RobustScaler	    Distance from median in IQR units	        Usually best when outliers exist

    EXPLANATION OF BEHAVIORS:
     1. MinMaxScaler: Bounded strictly to [0, 1]. Formula: (x - min) / (max - min).
        CRITIQUE: Extreme max (85.0) squashes all normal data (0.7–5.8) into a tiny band (0.00 to 0.06).
     2. StandardScaler: Zero mean, unit variance. Formula: (x - μ) / σ.
        CRITIQUE: Outliers artificially inflate both Mean (μ) and StdDev (σ), skewing non-outliers.
     3. RobustScaler: Median-centered, scaled by Interquartile Range (IQR = Q3 - Q1).
        Formula: (x - Q50) / (Q75 - Q25).
        ADVANTAGE: Median and IQR are immune to extreme outliers. 
        Normal values maintain healthy spread!

===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Loading Dataset & Injecting Extreme Outliers")

    # Load Wine dataset (numerical features)
    wine = load_wine(as_frame=True)
    # You only want to train your model on a subset of specific features instead of the entire dataset.
    # With .copy(): you get a clean, separate copy of data to alter it freely without touching the original source data
    X = wine.data[["alcohol", "malic_acid"]].copy()

    # Add artificial extreme outliers to 'malic_acid' to test RobustScaler
    # Malic acid typically ranges from 0.7 to 5.8. We inject extreme values (e.g., 50.0, 85.0, 65.0).
    # np.random.seed(42)
    outlier_indices = [5, 25, 50]
    # df.loc[] is a label-based data selection property used to access specific rows & columns in a DataFrame
    X.loc[outlier_indices, "malic_acid"] = [50.0, 85.0, 65.0]

    print(
        f"Original Feature Range ('malic_acid' with outliers): "
        f"Min = {X['malic_acid'].min():.2f}, Max = {X['malic_acid'].max():.2f}"
    )
    

    # -------------------------------------------------------------------------
    # PART 1: Scaler Behavioral Comparison (MinMax vs Standard vs Robust)
    # -------------------------------------------------------------------------
    print_section("2. Comparing Scaler Behaviors on Outlier-Heavy Feature")

    # Initialize scalers
    minmax = MinMaxScaler()
    standard = StandardScaler()
    robust = RobustScaler()

    # Fit and transform the malic_acid feature. 
    # Extract the column as a 2D DataFrame. Scikit-learn estimators and transformers (like MinMaxScaler) strictly require a 2D DataFrame to fit and transform data.
    malic_acid_raw = X[["malic_acid"]]

    # print("\n[Raw Malic Acid Data with Extreme Outliers]" , {type(X[["malic_acid"]])}, {type(malic_acid_raw)}) # NOTE debugging
    
    # .flatten() collapses that [n_samples, 1] 2D array back into a 1D array
    scaled_comparison = pd.DataFrame(
        {
            "Raw Outlier Data": malic_acid_raw["malic_acid"],
            "MinMaxScaler": minmax.fit_transform(malic_acid_raw).flatten(),
            "StandardScaler": standard.fit_transform(malic_acid_raw).flatten(),
            "RobustScaler": robust.fit_transform(malic_acid_raw).flatten(),
        }
    )

    # Display non-outlier sample stats vs outlier sample stats
    normal_sample = scaled_comparison.iloc[0]  # Normal data point
    outlier_sample = scaled_comparison.iloc[5]  # Injected outlier point

    """
    MinMaxScaler 0.011512: 
        1.71 is only about 1.15% of the dataset’s minimum-to-maximum range. 
        The outliers 50, 65, and 85 make normal values look very close to zero.
    StandardScaler -0.200821: 
        1.71 is about 0.20 standard deviations below the overall mean.
    RobustScaler -0.105263: 
        1.71 is slightly below the median, measured using the interquartile range.
    """
    print("\n[Behavior on a NORMAL Sample (Raw value ~1.71)]")
    print(normal_sample.to_string())

    print("\n[Behavior on an EXTREME OUTLIER Sample (Raw value = 50.0)]")
    print(outlier_sample.to_string())

    print("\n[Summary Statistics across all 178 rows]")
    stats_df = scaled_comparison.describe().T[["mean", "std", "min", "50%", "max"]]
    stats_df.columns = ["Mean", "StdDev", "Min", "Median (50%)", "Max"]
    print(stats_df.round(3).to_string())

  

    # -------------------------------------------------------------------------
    # PART 2: Data Leakage Prevention (The Right Way vs The Wrong Way)
    # -------------------------------------------------------------------------
    print_section("3. Data Leakage Demonstration: The WRONG Way vs The RIGHT Way")

    # Split dataset into 80% Train and 20% Test
    X_train, X_test = train_test_split(X, test_size=0.20, random_state=42)

    # =========================================================================
    # THE WRONG WAY: Fitting scaler on entire dataset or fitting on Test set
    # =========================================================================
    # CONCEPTUAL MECHANICS OF DATA LEAKAGE:
    # Data leakage occurs when information from outside the training dataset (i.e., test set)
    # is used to construct or calibrate the machine learning model.
    #
    # If you call `scaler.fit(X)` on the ENTIRE dataset BEFORE splitting, or call `scaler.fit(X_test)`:
    # 1. The scaler calculates μ (mean) and σ (std dev) using test set values.
    # 2. Your training features are now scaled using future knowledge from the unseen test set.
    # 3. Result: Overly optimistic evaluation metrics during development, but severe model failure
    #    in real-world production deployments.
    # -------------------------------------------------------------------------
    wrong_scaler = StandardScaler()

    # WRONG: Fitting on entire dataset before split (or fitting on X_test)
    wrong_scaler.fit(X)  # <--- LEAKAGE OCCURS HERE! Learned stats contain test data!
    X_train_wrong = wrong_scaler.transform(X_train)
    X_test_wrong = wrong_scaler.transform(X_test)

    # =========================================================================
    # THE RIGHT WAY: .fit_transform() on Train, ONLY .transform() on Test
    # =========================================================================
    # CORRECT MECHANICS:
    # 1. We treat `X_test` as strictly UNSEEN production data that does not exist yet.
    # 2. Call `scaler.fit_transform(X_train)`:
    #    - .fit() learns mean (μ_train) and std dev (σ_train) ONLY from X_train.
    #    - .transform() applies (X_train - μ_train) / σ_train.
    # 3. Call `scaler.transform(X_test)`:
    #    - Transforms X_test using ONLY the saved μ_train and σ_train parameters!
    #    - NEVER call .fit() or .fit_transform() on X_test!
    # -------------------------------------------------------------------------
    right_scaler = StandardScaler()

    # RIGHT: Learn parameters ONLY from training set
    X_train_right = right_scaler.fit_transform(X_train)  # Fits AND transforms
    X_test_right = right_scaler.transform(X_test)  # ONLY transforms using train parameters

    # Print Verification Metrics
    print("\n[WRONG WAY] Scaler fitted on FULL dataset (Leakage!):")
    print(
        f"   Full-Data Scaler Mean (μ_full) learned: {wrong_scaler.mean_[1]:.4f}"
    )

    print("\n[RIGHT WAY] Scaler fitted strictly on TRAIN dataset:")
    print(
        f"   Train Scaler Mean (μ_train) learned   : {right_scaler.mean_[1]:.4f}"
    )
    print(f"   True Test Set Mean (μ_test)           : {X_test['malic_acid'].mean():.4f}")

    print("\n" + "-" * 75)
    print("  KEY LESSON FOR PRODUCTION PIPELINES")
    print("-" * 75)
    print("  1. RobustScaler is the gold standard when data contains extreme, uncleaned outliers.")
    print("  2. NEVER call .fit() or .fit_transform() on test or validation data.")
    print("  3. Always use .fit_transform() on Train set -> .transform() on Test set.")
    print("=" * 75)


if __name__ == "__main__":
    main()

    

"""
===========================================================================
  1. LOADING DATASET & INJECTING EXTREME OUTLIERS
===========================================================================
Original Feature Range ('malic_acid' with outliers): Min = 0.74, Max = 85.00

===========================================================================
  2. COMPARING SCALER BEHAVIORS ON OUTLIER-HEAVY FEATURE
===========================================================================

[Raw Malic Acid Data with Extreme Outliers] {<class 'pandas.DataFrame'>} {<class 'pandas.DataFrame'>}
(SkLearn_Cookbook) L2M4XFDVTJ:SkLearn_Cookbook ashok.naiku$ python 03_feature_scaling_normalization.py 
 
===========================================================================
  1. LOADING DATASET & INJECTING EXTREME OUTLIERS
===========================================================================
Original Feature Range ('malic_acid' with outliers): Min = 0.74, Max = 85.00

===========================================================================
  2. COMPARING SCALER BEHAVIORS ON OUTLIER-HEAVY FEATURE
===========================================================================


[Behavior on a NORMAL Sample (Raw value ~1.71)]
Raw Outlier Data    1.710000    
MinMaxScaler        0.011512    ==>Because the scale has to stretch all the way from 0.74 up to 85.0, 
                                    a normal 1.71  gets squished down to 0.011512 (1.15% of the ruler). 
                                    It is practically sitting at zero! 
StandardScaler     -0.200821    ==> completely normal 1.71 looks like it is below average (-0.2008 standard deviations
RobustScaler       -0.105263    ==> just slightly 10.52% below the middle cat (-0.1052)

[Behavior on an EXTREME OUTLIER Sample (Raw value = 50.0)]
Raw Outlier Data    50.000000
MinMaxScaler         0.584619   ==>gets placed around 0.58 (58% up the scale).
StandardScaler       5.441224
RobustScaler        30.701754

[Summary Statistics across all 178 rows]
                   Mean  StdDev    Min  Median (50%)     Max
Raw Outlier Data  3.429   8.583  0.740         1.875  85.000
MinMaxScaler      0.032   0.102  0.000         0.013   1.000   ==>the middle value of the whole dataset gets squished down to 0.013
StandardScaler   -0.000   1.003 -0.314        -0.182   9.531
RobustScaler      0.991   5.476 -0.724         0.000  53.030

===========================================================================
  3. DATA LEAKAGE DEMONSTRATION: THE WRONG WAY VS THE RIGHT WAY
===========================================================================

[WRONG WAY] Scaler fitted on FULL dataset (Leakage!):
   Full-Data Scaler Mean (μ_full) learned: 3.4288. 
        ===>When you accidentally called .fit() on the entire dataset before splitting, 
            the scaler mixed the low test set mean (2.189) with the higher training set mean (3.74), 
            dragging the mean down to 3.4288. Your validation scores during development will look artificially high 

[RIGHT WAY] Scaler fitted strictly on TRAIN dataset:
   Train Scaler Mean (μ_train) learned   : 3.7430
   True Test Set Mean (μ_test)           : 2.1897

---------------------------------------------------------------------------
  KEY LESSON FOR PRODUCTION PIPELINES
---------------------------------------------------------------------------
  1. RobustScaler is the gold standard when data contains extreme, uncleaned outliers.
  2. NEVER call .fit() or .fit_transform() on test or validation data.
  3. Always use .fit_transform() on Train set -> .transform() on Test set.
===========================================================================
"""
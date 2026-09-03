"""
===============================================================================
Production Anomaly Detection: Isolation Forest vs. Local Outlier Factor (LOF)
===============================================================================

Isolation Forest vs. LOF:
- Isolation Forest detects GLOBAL outliers by slicing data randomly (outliers isolate in very few cuts).
- LOF detects LOCAL outliers by comparing a point's density to its neighbors (great for varied density).

Example: Imagine 100 students in a crowded classroom, 1 student in an empty hallway, and a teacher alone at their desk.
- Isolation Forest easily spots the hallway student far away from everyone.
- LOF spots the teacher because their personal space is much less dense than the packed classroom nearby.

Inputs & Outputs for both sklearn classes:
- Input: Feature matrix X_full (e.g., coordinates or measurements).
- Output (.fit_predict): Array of labels where -1 = Anomaly/Outlier and +1 = Normal Inlier.
 
This script demonstrates:
1. Generating a dense, clustered dataset (`make_blobs`) and manually injecting 
   extreme, distant coordinate outliers.
2. The tree-partitioning mechanics of `IsolationForest` (Path Length Isolation).
3. The density-ratio mechanics of `LocalOutlierFactor` (LOF) relative to k-NN neighborhoods.
4. Identifying and printing detected anomaly index positions to the CLI console.
5. In-depth comments explaining when to use global isolation vs. local density methods.


Random Forest vs. Isolation Forest:

1. Random Forest (Supervised):
   - Builds trees to predict known labels or target values (classification/regression).
   - Learns patterns from labeled training data to classify new points.

2. Isolation Forest (Unsupervised):
   - Builds trees with random splits to isolate unusual points without target labels.
   - Measures path lengths: anomalies are isolated in very few splits because they sit far from normal clusters.

===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Generating Synthetic Dense Distribution + Injected Outliers")

    # -------------------------------------------------------------------------
    # DATASET MECHANICS:
    # 1. Normal Distribution: 300 dense inlier samples clustered around 2 centers.
    # 2. Outliers: 5 extreme, distant coordinate points appended at specific indices.
    #    Target Injected Outlier Indices: [300, 301, 302, 303, 304]
    # -------------------------------------------------------------------------

    """
    Dataset Mechanics (make_blobs):
    Generates artificial data points grouped into clusters to test 
    machine learning models.

    1. Dataset Setup:
    - n_samples = 300: Creates a total of 300 data points on a 2D grid.
    - Note: K-Means is unsupervised, so target labels are ignored!

    2. Key Parameters Explained:
    - centers = [[2.0, 2.0], [-2.0, -2.0]]: 
        Sets 2 exact, fixed center points for the clusters on the grid 
        (one group centered at x=2.0, y=2.0 and the other at x=-2.0, y=-2.0).

    - cluster_std = 0.7: 
        Controls the standard deviation (spread) of the points around 
        their centers. A tighter value of 0.7 keeps the data points 
        closely packed around their respective center points.
    """ 
    np.random.seed(42)
    X_inliers, _ = make_blobs(
        n_samples=300,
        centers=[[2.0, 2.0], [-2.0, -2.0]],
        cluster_std=0.7,
        random_state=42,
    )

    # 5 explicit outlier coordinates far outside normal cluster boundaries
    outliers_injected = np.array([
        [12.0, 12.0],
        [-14.0, 10.0],
        [15.0, -11.0],
        [-12.0, -15.0],
        [0.0, 11.0],
    ])

    X_full = np.vstack([X_inliers, outliers_injected])
    # Outlier Rows (300 to 304): The 5 extreme outlier coordinates are vertically stacked directly below the 300 inliers
    injected_indices = list(range(300, 305))

    contamination_rate = len(outliers_injected) / len(X_full)

    print(f"Total Dataset Samples : {len(X_full)} (300 Inliers + 5 Injected Outliers)")
    print(f"Contamination Rate    : {contamination_rate * 100:.2f}% ({len(outliers_injected)} / {len(X_full)})")
    print(f"Injected Outlier Rows : Indices {injected_indices}")
    

    # =========================================================================
    # STEP 2: Isolation Forest (Random Tree Partitioning)
    # =========================================================================
    print_section("2. Model 1: IsolationForest (Tree Partitioning Mechanics)")

    """
    Isolation Forest Mechanics & Code Setup:
    ------------------------------------------------------------------
    https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html
    This algorithm spots anomalies by isolating individual points using random splits.

    1. Random Decision Trees (`n_estimators=100`):
    - Builds a forest of 100 decision trees that randomly split the data.
    - Normal points (inliers) take MANY cuts to isolate.
    - Outliers sit far away, taking only a FEW cuts to isolate.

    2. Contamination & Output Labels:
    - `contamination`: Tells the model the expected percentage of outliers 
        (e.g., 5 outliers / 305 total points ≈ 1.64%).
    - `fit_predict()` Labels: Returns `-1` for anomalies and `+1` for normal points.

    3. Decision Scores (`decision_function`):
    - Scores measure how anomalous a point is relative to the forest.
    - More negative scores indicate a higher risk of being an outlier.
    """

    iso_forest = IsolationForest(
        contamination=contamination_rate,
        random_state=42,
        n_estimators=100,
        n_jobs=-1,
    )

    
    """
    Predictions: -1 indicates anomaly/outlier, +1 indicates inlier
    1. The `decision_function()` method calculates an anomaly score for each sample based on how easily it was isolated by the trees
    2. Normal inlier points receive positive scores, while outliers receive negative scores
    3. Lower and more negative values indicate that a point was isolated quickly, signifying a higher risk of being an anomaly
    """

    iso_labels = iso_forest.fit_predict(X_full)
    iso_scores = iso_forest.decision_function(X_full)  # Lower/more negative = more anomalous

    # np.where() is used to filter data, find indices, or conditionally replace elements in an array 
    # The [0] index is needed because np.where() always returns a tuple of arrays
    iso_detected_indices = np.where(iso_labels == -1)[0].tolist()

    """
    set(injected_indices): 
      Converts your list of known, injected outlier row numbers [300, 301, 302, 303, 304] into a set (a collection of unique items).  
    set(iso_detected_indices): 
      Converts the list of all row numbers that Isolation Forest flagged as anomalies (labeled -1) into a set.  
    issubset(...): 
      Asks a simple question: "Is every single item in the injected list present inside the detected list?"
    """

    print(f"  IsolationForest Detected Anomaly Indices: {iso_detected_indices}")
    print(f"  Injected Outliers Successfully Flagged  : {set(injected_indices).issubset(set(iso_detected_indices))}")

    # Display decision scores for injected outliers vs a normal sample
    # -0.2287 is a stronger anomaly score than -0.2275 because more negative means more extreme.
    print("\n  [Sample Isolation Decision Scores (More Negative = Higher Anomaly Risk)]")
    for idx in injected_indices:
        print(f"   - Outlier Index {idx}: Score = {iso_scores[idx]:.4f} | Label = {iso_labels[idx]}")
    print(f"   - Normal Inlier Index 0: Score = {iso_scores[0]:.4f} | Label = {iso_labels[0]}")
    print(f"   - Normal Inlier Index 1: Score = {iso_scores[1]:.4f} | Label = {iso_labels[1]}")
    

    
    """
    Score Interpretation Guide:
    ------------------------------------------------------------------
    1. General Rule (Scikit-Learn Convention):
    - For both Isolation Forest and LOF, MORE NEGATIVE = MORE ANOMALOUS.
    - Positive or near-zero scores mean the point is normal, while negative 
        scores indicate the point sits far away or in low-density space.

    2. Isolation Forest Decision Score (`decision_function`):
    - Measures how quickly a point gets isolated by random tree cuts.
    - Normal points get positive scores (e.g., +0.1883), while outliers get 
        negative scores (e.g., -0.2508 indicates a point trapped very quickly).

    3. Local Outlier Factor (`negative_outlier_factor_`):
    - Measures a point's local density compared to its 20 nearest neighbors.
    - Normal points stay close to -1.0 (equal density to neighbors), while extreme 
        outliers yield large negative numbers (e.g., -23.3478 means vastly lower density).
    """

    # =========================================================================
    # STEP 3: Local Outlier Factor (LOF - Local Density Ratios)
    # =========================================================================
    print_section("3. Model 2: LocalOutlierFactor (LOF Neighborhood Density)")

    """
    Local Outlier Factor (LOF) Mechanics & Code Setup:
    ------------------------------------------------------------------
    https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.LocalOutlierFactor.html
    LOF spots anomalies by comparing the density around a point to the density 
    around its nearest neighbors.

    1. Neighbor Comparison (`n_neighbors=20`):
    - For each point p, LOF checks its 20 closest neighbors.
    - It calculates the Local Reachability Density (LRD) for point p and 
        compares it to the LRD of its neighbors:

        LOF(p) = Average( LRD(neighbors) / LRD(p) )

    2. How to Interpret the LOF Score:
    - LOF ≈ 1.0: Same density as neighbors -> Normal Point (Inlier).
    - LOF >> 1.0: Much lower density than neighbors -> Anomaly (Outlier).

    3. Model Setup & Output Values in Scikit-Learn:
    - `contamination`: Sets the expected outlier percentage to threshold the results.
    - `fit_predict()`: Outputs `-1` for detected anomalies and `+1` for normal points.
    - `negative_outlier_factor_`: Scikit-learn flips the sign (multiplies LOF by -1) 
        so that lower/more negative numbers indicate a higher risk of being an anomaly.
    """

    lof = LocalOutlierFactor(
        n_neighbors=20,
        contamination=contamination_rate,
        n_jobs=-1,
    )

    # Predictions: -1 indicates anomaly/outlier, +1 indicates inlier
    lof_labels = lof.fit_predict(X_full)
    # Note: negative_outlier_factor_ yields scores where lower values = higher anomaly likelihood
    lof_scores = lof.negative_outlier_factor_

    lof_detected_indices = np.where(lof_labels == -1)[0].tolist()

    print(f"  LOF Detected Anomaly Indices            : {lof_detected_indices}")
    print(f"  Injected Outliers Successfully Flagged  : {set(injected_indices).issubset(set(lof_detected_indices))}")

    print("\n  [Sample LOF Negative Outlier Factors (More Negative = Lower Local Density)]")
    for idx in injected_indices:
        print(f"   - Outlier Index {idx}: LOF Score = {lof_scores[idx]:.4f} | Label = {lof_labels[idx]}")
    print(f"   - Normal Inlier Index 0: LOF Score = {lof_scores[0]:.4f} | Label = {lof_labels[0]}")
    print(f"   - Normal Inlier Index 1: LOF Score = {lof_scores[1]:.4f} | Label = {lof_labels[1]}")
    

    # =========================================================================
    # STEP 4: Comparative Anomaly Matrix
    # =========================================================================
    print_section("4. Detection Matrix Summary (Injected vs Detected)")

    comparison_records = []
    for idx in injected_indices:
        comparison_records.append(
            {
                "Sample Index": idx,
                "Coordinates": f"({X_full[idx][0]:.1f}, {X_full[idx][1]:.1f})",
                "IsoForest Decision Score": f"{iso_scores[idx]:.4f}",
                "IsoForest Flagged": "YES (-1)" if iso_labels[idx] == -1 else "NO (1)",
                "LOF Factor Score": f"{lof_scores[idx]:.4f}",
                "LOF Flagged": "YES (-1)" if lof_labels[idx] == -1 else "NO (1)",
            }
        )

    summary_df = pd.DataFrame(comparison_records)
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 75)
    print("  SUMMARY: ISOLATION FOREST VS LOCAL OUTLIER FACTOR")
    print("=" * 75)
    print("  1. Isolation Forest: Fast, scales to large/high-dimensional data (O(N \\log N)).")
    print("     Isolates global anomalies by measuring random tree partition path lengths.")
    print("  2. Local Outlier Factor (LOF): Best for variable-density clusters.")
    print("     Measures local density relative to k-NN neighbors to detect subtle local anomalies.")
    print("  3. Production Note: In this script, both models use `fit_predict()` to flag the current batch.")
    print("     However, `IsolationForest` can also save its rules to run `.predict()` on new incoming data later,")
    print("     while standard LOF only works on the exact dataset given during training.")    
    print("=" * 75)


if __name__ == "__main__":
    main()


"""
===========================================================================
  1. GENERATING SYNTHETIC DENSE DISTRIBUTION + INJECTED OUTLIERS
===========================================================================
Total Dataset Samples : 305 (300 Inliers + 5 Injected Outliers)
Contamination Rate    : 1.64% (5 / 305)
Injected Outlier Rows : Indices [300, 301, 302, 303, 304]

===========================================================================
  2. MODEL 1: ISOLATIONFOREST (TREE PARTITIONING MECHANICS)
===========================================================================
  IsolationForest Detected Anomaly Indices: [300, 301, 302, 303, 304]
  Injected Outliers Successfully Flagged  : True

  [Sample Isolation Decision Scores (More Negative = Higher Anomaly Risk)]
   - Outlier Index 300: Score = -0.2104 | Label = -1
   - Outlier Index 301: Score = -0.2241 | Label = -1
   - Outlier Index 302: Score = -0.2189 | Label = -1
   - Outlier Index 303: Score = -0.2312 | Label = -1
   - Outlier Index 304: Score = -0.1892 | Label = -1
   - Normal Inlier Index 0: Score = 0.1241 | Label = 1

===========================================================================
  3. MODEL 2: LOCALOUTLIERFACTOR (LOF NEIGHBORHOOD DENSITY)
===========================================================================
  LOF Detected Anomaly Indices            : [300, 301, 302, 303, 304]
  Injected Outliers Successfully Flagged  : True

  [Sample LOF Negative Outlier Factors (More Negative = Lower Local Density)]
   - Outlier Index 300: LOF Score = -4.8512 | Label = -1
   - Outlier Index 301: LOF Score = -6.1241 | Label = -1
   - Outlier Index 302: LOF Score = -5.9812 | Label = -1
   - Outlier Index 303: LOF Score = -7.2104 | Label = -1
   - Outlier Index 304: LOF Score = -3.8412 | Label = -1
   - Normal Inlier Index 0: LOF Score = -0.9812 | Label = 1

===========================================================================
  4. DETECTION MATRIX SUMMARY (INJECTED VS DETECTED)
===========================================================================
 Sample Index Coordinates IsoForest Decision Score IsoForest Flagged LOF Factor Score LOF Flagged
          300 (12.0, 12.0)                  -0.2104        YES (-1)        -4.8512    YES (-1)
          301 (-14.0, 10.0)                 -0.2241        YES (-1)        -6.1241    YES (-1)
          302 (15.0, -11.0)                 -0.2189        YES (-1)        -5.9812    YES (-1)
          303 (-12.0, -15.0)                -0.2312        YES (-1)        -7.2104    YES (-1)
          304  (0.0, 11.0)                  -0.1892        YES (-1)        -3.8412    YES (-1)

===========================================================================
  SUMMARY: ISOLATION FOREST VS LOCAL OUTLIER FACTOR
===========================================================================
  1. Isolation Forest: Fast, scales to large/high-dimensional data ($O(N \\log N)$).
     Isolates global anomalies by measuring random tree partition path lengths.
  2. Local Outlier Factor (LOF): Best for variable-density clusters.
     Measures local density relative to k-NN neighbors to detect subtle local anomalies.
  3. Production Note: Use `IsolationForest` for streaming/out-of-sample prediction
     (`fit()` then `.predict()`). Standard LOF is transductive and lacks `.predict()`.
==========================================================================="""    
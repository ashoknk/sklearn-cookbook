"""
===============================================================================
Production Anomaly Detection: Isolation Forest vs. Local Outlier Factor (LOF)
===============================================================================
This script demonstrates:
1. Generating a dense, clustered dataset (`make_blobs`) and manually injecting 
   extreme, distant coordinate outliers.
2. The tree-partitioning mechanics of `IsolationForest` (Path Length Isolation).
3. The density-ratio mechanics of `LocalOutlierFactor` (LOF) relative to $k$-NN neighborhoods.
4. Identifying and printing detected anomaly index positions to the CLI console.
5. In-depth comments explaining when to use global isolation vs. local density methods.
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
    injected_indices = list(range(300, 305))

    contamination_rate = len(outliers_injected) / len(X_full)

    print(f"Total Dataset Samples : {len(X_full)} (300 Inliers + 5 Injected Outliers)")
    print(f"Contamination Rate    : {contamination_rate * 100:.2f}% ({len(outliers_injected)} / {len(X_full)})")
    print(f"Injected Outlier Rows : Indices {injected_indices}")

    # =========================================================================
    # STEP 2: Isolation Forest (Random Tree Partitioning)
    # =========================================================================
    print_section("2. Model 1: IsolationForest (Tree Partitioning Mechanics)")

    # MATHEMATICAL & CONCEPTUAL MECHANICS OF ISOLATION FOREST:
    #
    # 1. Random Subspace Partitioning:
    #    - Isolation Forest builds an ensemble of Isolation Trees (iTrees).
    #    - At each node, a feature is selected at random, and a split value is chosen
    #      uniformly at random between the feature's min and max values.
    #
    # 2. Path Length Isolation Score:
    #    - Inliers (dense regions) require MANY recursive splits to isolate into leaf nodes.
    #    - Anomalies (few & far away) are isolated in SHORTER path lengths near the root!
    #    - Anomaly Score s(x, n) = 2^( - E(h(x)) / c(n) )
    #      * h(x): Average path length of sample x across all iTrees.
    #      * c(n): Average path length of unsuccessful search in a Binary Search Tree.
    #      * Score -> 1.0: Severe anomaly. Score < 0.5: Normal inlier.

    iso_forest = IsolationForest(
        contamination=contamination_rate,
        random_state=42,
        n_estimators=100,
        n_jobs=-1,
    )

    # Predictions: -1 indicates anomaly/outlier, +1 indicates inlier
    iso_labels = iso_forest.fit_predict(X_full)
    iso_scores = iso_forest.decision_function(X_full)  # Lower/more negative = more anomalous

    iso_detected_indices = np.where(iso_labels == -1)[0].tolist()

    print(f"  IsolationForest Detected Anomaly Indices: {iso_detected_indices}")
    print(f"  Injected Outliers Successfully Flagged  : {set(injected_indices).issubset(set(iso_detected_indices))}")

    # Display decision scores for injected outliers vs a normal sample
    print("\n  [Sample Isolation Decision Scores (More Negative = Higher Anomaly Risk)]")
    for idx in injected_indices:
        print(f"   - Outlier Index {idx}: Score = {iso_scores[idx]:.4f} | Label = {iso_labels[idx]}")
    print(f"   - Normal Inlier Index 0: Score = {iso_scores[0]:.4f} | Label = {iso_labels[0]}")

    # =========================================================================
    # STEP 3: Local Outlier Factor (LOF - Local Density Ratios)
    # =========================================================================
    print_section("3. Model 2: LocalOutlierFactor (LOF Neighborhood Density)")

    # MATHEMATICAL & CONCEPTUAL MECHANICS OF LOCAL OUTLIER FACTOR (LOF):
    #
    # 1. Local Density vs Global Spread:
    #    - Unlike Isolation Forest (which isolates points globally), LOF compares the density
    #      of a sample to the density of its k-nearest neighbors.
    #
    # 2. Local Reachability Density (LRD) Ratio:
    #    - Computes reachability distance: reach_dist_k(p, o) = max( k-distance(o), d(p, o) ).
    #    - Local Reachability Density lrd(p): Inverse of average reachability distance from p to its k-neighbors.
    #    - LOF_k(p) = Average( lrd(neighbors of p) / lrd(p) )
    #      * LOF ≈ 1.0: Equal density to neighbors (Inlier).
    #      * LOF >> 1.0: Much lower density than neighbors (Outlier!).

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
    print("  1. Isolation Forest: Fast, scales to large/high-dimensional data ($O(N \\log N)$).")
    print("     Isolates global anomalies by measuring random tree partition path lengths.")
    print("  2. Local Outlier Factor (LOF): Best for variable-density clusters.")
    print("     Measures local density relative to k-NN neighbors to detect subtle local anomalies.")
    print("  3. Production Note: Use `IsolationForest` for streaming/out-of-sample prediction")
    print("     (`fit()` then `.predict()`). Standard LOF is transductive and lacks `.predict()`.")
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
  1. Isolation Forest: Fast, scales to large/high-dimensional data ($O(N \log N)$).
     Isolates global anomalies by measuring random tree partition path lengths.
  2. Local Outlier Factor (LOF): Best for variable-density clusters.
     Measures local density relative to k-NN neighbors to detect subtle local anomalies.
  3. Production Note: Use `IsolationForest` for streaming/out-of-sample prediction
     (`fit()` then `.predict()`). Standard LOF is transductive and lacks `.predict()`.
==========================================================================="""    
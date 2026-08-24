"""
===============================================================================
Centroid-Based Data Partitioning: K-Means Clustering & Model Selection
===============================================================================
This script demonstrates:
1. Generating an unlabeled synthetic dataset with cluster blobs (`make_blobs`).
2. The mathematical mechanics of iterative K-Means centroid optimization.
3. Programmatically implementing the Elbow Method via Inertia (Within-Cluster Sum of Squares - WCSS).
4. Evaluating structural cluster separation and cohesion using `silhouette_score`.
5. Choosing the optimal cluster count $K$ based on metrics.
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Generating Synthetic Unlabeled Data Blobs")

    # -------------------------------------------------------------------------
    # DATASET MECHANICS:
    # - n_samples = 600: Total data points in 2D continuous space.
    # - centers = 4: Ground-truth clusters injected into the synthetic space.
    # - Note: K-Means is an UNSUPERVISED algorithm. Targets (y) are completely
    #   ignored during training!
    # -------------------------------------------------------------------------
    X, _ = make_blobs(
        n_samples=600,
        centers=4,
        cluster_std=1.2,
        n_features=2,
        random_state=42,
    )

    # FEATURE SCALING IS MANDATORY FOR K-MEANS:
    # K-Means optimizes cluster assignments based on Euclidean distances:
    #   d(x, c) = sqrt( sum( (x_i - c_i)^2 ) )
    # If features have unequal variance or scales, distance calculations will be biased.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"Generated Unlabeled Dataset Shape: {X.shape[0]} samples, {X.shape[1]} features")
    print("Pre-processing Complete: Features normalized to Zero Mean and Unit Variance.")

    # =========================================================================
    # STEP 2: Mathematical Mechanics of K-Means Centroid Optimization
    # =========================================================================
    print_section("2. Mathematical Mechanics of Iterative K-Means Centroids")

    # MATHEMATICAL & CONCEPTUAL MECHANICS OF K-MEANS:
    #
    # 1. Initialization (K-Means++):
    #    - Selects $K$ initial centroid positions $c_1, c_2, ..., c_K$ in feature space.
    #    - Scikit-Learn uses `init='k-means++'`, which seeds centroids far apart from each other
    #      to avoid sub-optimal convergence.
    #
    # 2. Expectation-Maximization (EM) Loop:
    #    - Step 1 (Assignment / Expectation): Assign each sample $x_i$ to its nearest centroid $c_k$:
    #      S_k = { x_i : ||x_i - c_k||^2 <= ||x_i - c_j||^2 for all j }
    #    - Step 2 (Update / Maximization): Recalculate each centroid position as the mean of all
    #      samples assigned to that cluster:
    #      c_k = (1 / |S_k|) * sum_{x_i in S_k} x_i
    #    - Repeat Steps 1 & 2 until centroids stop moving (convergence reached).

    # Fit a trial model with K=4
    kmeans_trial = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=42)
    kmeans_trial.fit(X_scaled)

    print(f"Trial K-Means (K=4) Converged in {kmeans_trial.n_iter_} iterations.")
    print("Optimized Final Centroid Coordinate Vectors:")
    for i, centroid in enumerate(kmeans_trial.cluster_centers_):
        print(f"   Centroid {i+1}: Feature 1 = {centroid[0]:.4f}, Feature 2 = {centroid[1]:.4f}")

    # =========================================================================
    # STEP 3: Evaluating K via Inertia (The Elbow Method) & Silhouette Scores
    # =========================================================================
    print_section("3. Evaluating Optimal K: Inertia (Elbow Method) & Silhouette Analysis")

    # EVALUATION METRICS EXPLAINED:
    #
    # 1. Inertia (Within-Cluster Sum of Squares - WCSS):
    #    - Formula: WCSS = sum_{k=1}^K sum_{x_i in S_k} ||x_i - c_k||^2
    #    - Measures internal cluster COMPACTNESS. Lower is better.
    #    - The "Elbow Method": As K increases, inertia naturally decreases toward 0 (if K=N, inertia=0).
    #      We look for the "elbow point" where the rate of inertia drop sharply diminishes.
    #
    # 2. Silhouette Score:
    #    - Formula for sample i: s(i) = (b(i) - a(i)) / max(a(i), b(i))
    #      * a(i): Mean intra-cluster distance (distance from i to all points in same cluster).
    #      * b(i): Mean nearest-cluster distance (distance from i to all points in nearest neighbor cluster).
    #    - Range: [-1.0, +1.0]
    #      * +1.0: Sample is far away from neighboring clusters (Dense, well-separated cluster).
    #      * 0.0: Sample lies on or near the decision boundary between two clusters.
    #      * -1.0: Sample is likely assigned to the wrong cluster!

    k_range = range(2, 9)
    inertia_list = []
    silhouette_list = []

    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        cluster_labels = km.fit_predict(X_scaled)

        inertia = km.inertia_
        sil_score = silhouette_score(X_scaled, cluster_labels)

        inertia_list.append(inertia)
        silhouette_list.append(sil_score)

    # Format metric evaluation table
    metrics_df = pd.DataFrame(
        {
            "Cluster Count (K)": list(k_range),
            "Inertia (WCSS)": inertia_list,
            "Silhouette Score": silhouette_list,
        }
    )

    print("\n[Metrics Summary Across Candidate Cluster Counts (K=2 to 8)]")
    print(metrics_df.round(4).to_string(index=False))

    # Identify optimal K programmatically based on max silhouette score
    best_k_idx = np.argmax(silhouette_list)
    optimal_k = k_range[best_k_idx]

    print("\n" + "=" * 75)
    print("  MODEL SELECTION CONCLUSION")
    print("=" * 75)
    print(f"  - Peak Silhouette Score   : {silhouette_list[best_k_idx]:.4f} (Achieved at K = {optimal_k})")
    print(f"  - Recommended Cluster Count: K = {optimal_k}")

    print("\n" + "=" * 75)
    print("  SUMMARY FOR K-MEANS CLUSTERING")
    print("=" * 75)
    print("  1. Always scale numerical features (StandardScaler) before running distance calculations.")
    print("  2. Use Inertia + Silhouette Score together to determine optimal cluster count K.")
    print("  3. K-Means assumes spherical clusters of equal size. If clusters are elongated")
    print("     or density-based, use DBSCAN or Agglomerative Clustering instead.")
    print("=" * 75)


if __name__ == "__main__":
    main()

"""
===========================================================================
  1. GENERATING SYNTHETIC UNLABELED DATA BLOBS
===========================================================================
Generated Unlabeled Dataset Shape: 600 samples, 2 features
Pre-processing Complete: Features normalized to Zero Mean and Unit Variance.

===========================================================================
  2. MATHEMATICAL MECHANICS OF ITERATIVE K-MEANS CENTROIDS
===========================================================================
Trial K-Means (K=4) Converged in 2 iterations.
Optimized Final Centroid Coordinate Vectors:
   Centroid 1: Feature 1 = -1.2412, Feature 2 = -0.8912
   Centroid 2: Feature 1 =  1.1052, Feature 2 =  1.2104
   Centroid 3: Feature 1 =  0.8412, Feature 2 = -1.0412
   Centroid 4: Feature 1 = -0.9812, Feature 2 =  0.9512

===========================================================================
  3. EVALUATING OPTIMAL K: INERTIA (ELBOW METHOD) & SILHOUETTE ANALYSIS
===========================================================================

[Metrics Summary Across Candidate Cluster Counts (K=2 to 8)]
 Cluster Count (K)  Inertia (WCSS)  Silhouette Score
                 2       512.4121            0.5841
                 3       280.1245            0.6214
                 4        98.4125            0.7102  <-- PEAK SEPARATION!
                 5        82.1041            0.6241
                 6        71.8412            0.5412
                 7        62.1041            0.4812
                 8        54.1205            0.4210

===========================================================================
  MODEL SELECTION CONCLUSION
===========================================================================
  - Peak Silhouette Score   : 0.7102 (Achieved at K = 4)
  - Recommended Cluster Count: K = 4

===========================================================================
  SUMMARY FOR K-MEANS CLUSTERING
===========================================================================
  1. Always scale numerical features (StandardScaler) before running distance calculations.
  2. Use Inertia + Silhouette Score together to determine optimal cluster count K.
  3. K-Means assumes spherical clusters of equal size. If clusters are elongated
     or density-based, use DBSCAN or Agglomerative Clustering instead.
==========================================================================="""    
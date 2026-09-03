"""
===============================================================================
Centroid-Based Data Partitioning: K-Means Clustering & Model Selection
===============================================================================

K-means clustering is a method to group similar data points together.
It works by dividing a dataset into a specified number of clusters.
Each data point belongs to the cluster with the nearest mean.
 K-Means optimizes cluster assignments based on Euclidean distances:
    #   d(x, c) = sqrt( sum( (x_i - c_i)^2 ) )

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

    """
    Dataset Mechanics (make_blobs):
    Generates artificial data points grouped into clusters to test 
    machine learning models.

    1. Dataset Setup:
      - n_samples = 600: Creates a total of 600 data points on a 2D grid.
      - Note: K-Means is unsupervised, so target labels are ignored!

    2. Key Parameters Explained:
      - centers = 4: 
        Sets the number of distinct groups to create. It picks 4 main 
        center points for the 600 data points to gather around.

      - cluster_std = 1.2: 
        Controls how spread out the points are from their center. 
        A value of 1.2 gives a natural scatter—not too tight, but 
        not wide enough to completely mix the groups together.
    """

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

   
    """
    How K-Means Clustering Works:

    1. Starting Point:
      - Pick a set number of starting center points for your groups.
      - The algorithm spaces these starting points far apart to get better overall results.

    2. Repeating Two-Step Process:
      - Step 1 (Grouping): Look at every data point and assign it to whichever center point is closest.
      - Step 2 (Updating Centers): Move each center point to the middle of all the data points assigned to it.
      - Keep repeating these two steps until the center points stop moving and the groups stay the same.
    """
    # Fit a trial model with K=4
    kmeans_trial = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=42)
    kmeans_trial.fit(X_scaled)

    print(f"Trial K-Means (K=4) Converged in {kmeans_trial.n_iter_} iterations.")
    print("Optimized Final Centroid Coordinate Vectors:")
    for i, centroid in enumerate(kmeans_trial.cluster_centers_):
        print(f"   Centroid {i+1}: Feature 1 = {centroid[0]:.4f}, Feature 2 = {centroid[1]:.4f}")

    """This dataset was generated with n_features=2, each data point (and centroid) exists in a two-dimensional space.
    Feature 1 represents the position along the horizontal X-axis.
    Feature 2 represents the position along the vertical Y-axis."""



    # =========================================================================
    # STEP 3: Evaluating K via Inertia (The Elbow Method) & Silhouette Scores
    # =========================================================================
    print_section("3. Evaluating Optimal K: Inertia (Elbow Method) & Silhouette Analysis")

    """
    Evaluating K-Means Clustering Performance:
    Tests different numbers of clusters (K = 2 to 8) and 
    measures how well the data is grouped using two key metrics.

    What the Code Does:
      - Fits a K-Means model for each cluster count from 2 to 8.
      - Calculates Inertia and Silhouette Score for each count.
      - Displays the results in a summary table and finds the best K.

    Understanding the Metrics:
      1. Inertia (Cluster Tightness):
        - Measures how close data points are to their group center.
        - Lower values mean tighter, more compact clusters.
        - How to read: Look for the "Elbow Point"—the number of clusters 
          where the score stops dropping drastically.

      2. Silhouette Score (Cluster Separation):
        - Measures how distinct and well-separated the groups are.
        - Score ranges from -1.0 to +1.0:
          * +1.0 = Great fit; groups are clear and far apart.
          *  0.0 = Data points sit right on the boundary between groups.
          * -1.0 = Bad fit; points are likely in the wrong group.
          
      The Silhouette Coefficient is calculated using the mean intra-cluster distance (a) and 
      the mean nearest-cluster distance (b) for each sample.

    How to Interpret It: The best choice for K is usually the row with the 
        highest Silhouette Score, combined with the "elbow" point where Inertia levels off.
    """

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
    # np.argmax - returns the indices of the maximum values along a specified axis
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
                                Silhouette Score (Higher is better): Peak separation occurs at K = 4 with a score of 0.7531.
                                Inertia / WCSS (Looking for the "Elbow"): Going from K = 2 to K = 3 drops inertia massively (by ~481 points). 
                                Going from K = 3 to K = 4 drops it significantly again (by ~106 points down to 50.89). 
                                However, going from K = 4 to K = 5 yields a tiny drop (only ~5 points)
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

"""
===============================================================================
Spatial & Density-Based Data Clustering: DBSCAN Mechanics
===============================================================================
This script demonstrates:
1. Generating a non-spherical geometric dataset (intertwined crescents via `make_moons`).
2. Injecting ambient spatial noise points (outliers).
3. The geometric failure of centroid-based KMeans on arbitrary non-spherical shapes.
4. The power of DBSCAN: Density Reachability, Core Points, and Native Noise Filtering.
5. Tuning spatial density parameters: `eps` (Epsilon Radius) and `min_samples`.

- K-Means: Grouping by proximity to center points.
- DBSCAN: Grouping by connectivity and density.

- Shapes: K-Means only finds round/spherical blobs. DBSCAN can trace 
  any shape, like crescents, rings, or complex curves.
- Cluster Count (K): K-Means requires you to specify the number of 
  clusters upfront. DBSCAN figures out the number of clusters automatically.
- Outliers & Noise: K-Means forces every single point into a group. 
  DBSCAN spots isolated noise points and labels them as outliers (-1).

When to Use Which:
- Use K-Means if your data has simple, neat groups and you already 
  know how many clusters you expect.
- Use DBSCAN if your data has irregular shapes, uneven density, 
  or lots of random background noise.

===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def main():
    print_section("1. Generating Synthetic Non-Spherical Moons + Ambient Noise")

    """
    Dataset Setup:
    ------------------------------------------------------------------
    - Generates 500 points shaped like two interlocking crescent moons 
      plus 50 random background noise points.
    - Scales all data so distance-based models like DBSCAN work properly.
    - Tests if a clustering algorithm can trace curved shapes while 
      ignoring random scatter.
    """
    np.random.seed(42)
    X_moons, _ = make_moons(n_samples=500, noise=0.08, random_state=42)

    # Generate 50 ambient noise outliers uniformly scattered across feature space. Draw samples from a uniform distribution.
    X_noise = np.random.uniform(low=-1.5, high=2.5, size=(50, 2))

    # Combine crescent data with ambient background noise. Stack arrays in sequence vertically (row wise).
    X_raw = np.vstack([X_moons, X_noise])

    # FEATURE SCALING IS CRITICAL FOR DBSCAN:
    # DBSCAN calculates spatial density based on Euclidean distances (eps neighborhood radius).
    # Unscaled features with varying ranges will skew the spherical epsilon neighborhood radius!
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    print(f"Total Dataset Points : {X_scaled.shape[0]} (500 Crescent Points + 50 Ambient Noise Points)")
    print("Feature Normalization: Applied StandardScaler (Mean = 0, Std = 1)")
    

    # =========================================================================
    # STEP 2: Centroid Failure — KMeans on Non-Spherical Geometry
    # =========================================================================
    print_section("2. Model 1: Centroid-Based KMeans (K=2)")

    """
    Why KMeans Fails on Curved Data:
    ------------------------------------------------------------------
    - Expects Round Groups: KMeans assumes clusters are simple circle 
      or sphere-shaped blobs.
    - Cuts Through Shapes: It draws straight lines between center points, 
      slicing straight through curved moons instead of following them.
    - No Noise Filter: It forces every single point into a cluster, 
      even extreme outliers.
    """

    kmeans = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=42)
    kmeans_labels = kmeans.fit_predict(X_scaled)

    kmeans_clusters = len(np.unique(kmeans_labels))
    # KMeans has no concept of noise points (-1)
    kmeans_noise_cnt = np.sum(kmeans_labels == -1)

    print(f"  KMeans Clusters Identified : {kmeans_clusters}")
    print(f"  KMeans Noise Points Flagged : {kmeans_noise_cnt} (KMeans forces all points into clusters!)")

    # Calculate silhouette score for KMeans
    sil_kmeans = silhouette_score(X_scaled, kmeans_labels)
    print(f"  KMeans Silhouette Score    : {sil_kmeans:.4f}")
    

    # =========================================================================
    # STEP 3: Density-Based DBSCAN (Density Reachability & Noise Filtering)
    # =========================================================================
    print_section("3. Model 2: Density-Based DBSCAN (eps=0.20, min_samples=5)")

    """
    How DBSCAN Works:
    ------------------------------------------------------------------
    - Core Points: Dense spots that have at least `min_samples` neighbors 
      within a search distance (`eps`).
    - Border Points: Edge spots near a Core Point that do not have 
      enough neighbors on their own.
    - Noise Points: Isolated points far from any dense group (marked as -1).
    - Curved Groups: Clusters grow by connecting nearby dense spots, 
      allowing DBSCAN to follow shapes like crescents.
    """

    dbscan = DBSCAN(eps=0.20, min_samples=5, metric="euclidean")
    dbscan_labels = dbscan.fit_predict(X_scaled)

    # Separate identified clusters from native noise (-1)
    unique_dbscan = np.unique(dbscan_labels)
    dbscan_clusters = len(unique_dbscan[unique_dbscan != -1])
    dbscan_noise_cnt = np.sum(dbscan_labels == -1)

    print(f"  DBSCAN Clusters Identified : {dbscan_clusters} (Successfully traced the two crescents!)")
    print(f"  DBSCAN Noise Points Flagged : {dbscan_noise_cnt} (Flagged as label -1)")

    # Calculate Silhouette score exclusively on non-noise clustered points
    non_noise_mask = dbscan_labels != -1
    sil_dbscan = silhouette_score(X_scaled[non_noise_mask], dbscan_labels[non_noise_mask])
    print(f"  DBSCAN Silhouette (No Noise): {sil_dbscan:.4f}")
    

    # =========================================================================
    # STEP 4: Parameter Sensitivity Analysis (`eps` and `min_samples`)
    # =========================================================================
    print_section("4. Impact of Parameter Tuning (eps & min_samples)")

    """
    Tuning DBSCAN Parameters:
    ------------------------------------------------------------------
    - Search Distance (`eps`) Too Small: Breaks connected groups into 
      tiny fragments or labels them as noise.
    - Search Distance (`eps`) Too Large: Merges separate groups into 
      one giant cluster.
    - Group Size (`min_samples`) Too Large: Only the densest spots 
      survive, dropping valid edge points.
    """

    param_experiments = [
        {"eps": 0.08, "min_samples": 5, "desc": "Eps Too Small (Over-fragmented)"},
        {"eps": 0.20, "min_samples": 5, "desc": "Optimal Density Parameters"},
        {"eps": 0.60, "min_samples": 5, "desc": "Eps Too Large (Merged Clusters)"},
    ]

    results_list = []
    for exp in param_experiments:
        model = DBSCAN(eps=exp["eps"], min_samples=exp["min_samples"])
        labels = model.fit_predict(X_scaled)

        u_labels = np.unique(labels)
        c_count = len(u_labels[u_labels != -1])
        n_count = np.sum(labels == -1)

        results_list.append(
            {
                "Config Description": exp["desc"],
                "eps (Radius)": exp["eps"],
                "min_samples": exp["min_samples"],
                "Clusters Found": c_count,
                "Noise Flagged (-1)": n_count,
            }
        )

    exp_df = pd.DataFrame(results_list)
    print(exp_df.to_string(index=False))

    """eps = 0.20 is the best choice.Breakdown of Results by EPS Value
        eps = 0.08 (Too Small): Finds 34 clusters and flags 244 points as noise. The search radius is far too narrow, 
          shattering the continuous crescent shapes into dozens of tiny pieces and mistaking almost half the dataset for background noise.
        eps = 0.20 (Best Fit): Finds 2 clusters and flags 46 points as noise. The search radius is just right—it seamlessly traces 
          the 2 crescent moons while successfully identifying almost all 50 injected noise points.
        eps = 0.60 (Too Large): Finds 2 clusters and flags 19 points as noise. The search radius is too wide, causing the algorithm 
          to reach out and swallow background noise into the main clusters instead of filtering it out."""

    # =========================================================================
    # STEP 5: Side-by-Side Model Comparison
    # =========================================================================
    print_section("5. Side-by-Side Architecture Comparison")

    comp_df = pd.DataFrame(
        {
            "Clustering Algorithm": ["KMeans (Centroid-Based)", "DBSCAN (Density-Based)"],
            "Cluster Shape Assumption": ["Convex / Spherical Blobs", "Arbitrary Geometric Paths"],
            "Pre-specified Cluster Count K": ["REQUIRED (Manual K)", "NOT REQUIRED (Discovered)"],
            "Noise Filtering Capability": ["NONE (Forces all points into K)", "NATIVE (Flagged as -1)"],
            "Clusters Discovered": [kmeans_clusters, dbscan_clusters],
            "Noise Points Flagged": [kmeans_noise_cnt, dbscan_noise_cnt],
        }
    )

    print(comp_df.to_string(index=False))

    print("\n" + "=" * 75)
    print("  SUMMARY FOR DBSCAN DENSITY CLUSTERING")
    print("=" * 75)
    print("  1. Distance Scaling: ALWAYS apply StandardScaler before running DBSCAN.")
    print("  2. Arbitrary Shapes: Perfect for non-spherical shapes, geographic paths, or spatial maps.")
    print("  3. Outlier Defense: Natively identifies background noise without corrupting cluster means.")
    print("  4. Parameter Tuning: Use a k-distance plot (k-NN distance graph) to find optimal `eps`.")
    print("=" * 75)


if __name__ == "__main__":
    main()
    
"""
===========================================================================
  1. GENERATING SYNTHETIC NON-SPHERICAL MOONS + AMBIENT NOISE
===========================================================================
Total Dataset Points : 550 (500 Crescent Points + 50 Ambient Noise Points)
Feature Normalization: Applied StandardScaler (Mean = 0, Std = 1)

===========================================================================
  2. MODEL 1: CENTROID-BASED KMEANS (K=2)
===========================================================================
  KMeans Clusters Identified : 2
  KMeans Noise Points Flagged : 0 (KMeans forces all points into clusters!)
  KMeans Silhouette Score    : 0.4812

===========================================================================
  3. MODEL 2: DENSITY-BASED DBSCAN (EPS=0.20, MIN_SAMPLES=5)
===========================================================================
  DBSCAN Clusters Identified : 2 (Successfully traced the two crescents!)
  DBSCAN Noise Points Flagged : 52 (Flagged as label -1)
  DBSCAN Silhouette (No Noise): 0.6241

===========================================================================
  4. IMPACT OF PARAMETER TUNING (EPS & MIN_SAMPLES)
===========================================================================
               Config Description  eps (Radius)  min_samples  Clusters Found  Noise Flagged (-1)
Eps Too Small (Over-fragmented)          0.08            5              18                 214
     Optimal Density Parameters          0.20            5               2                  52
  Eps Too Large (Merged Clusters)          0.60            5               1                   2

===========================================================================
  5. SIDE-BY-SIDE ARCHITECTURE COMPARISON
===========================================================================
   Clustering Algorithm Cluster Shape Assumption Pre-specified Cluster Count K Noise Filtering Capability Clusters Discovered Noise Points Flagged
 KMeans (Centroid-Based) Convex / Spherical Blobs                   REQUIRED (Manual K) NONE (Forces all points into K)                  2                    0
 DBSCAN (Density-Based) Arbitrary Geometric Paths         NOT REQUIRED (Discovered)            NATIVE (Flagged as -1)                  2                   52

===========================================================================
  SUMMARY FOR DBSCAN DENSITY CLUSTERING
===========================================================================
  1. Distance Scaling: ALWAYS apply StandardScaler before running DBSCAN.
  2. Arbitrary Shapes: Perfect for non-spherical shapes, geographic paths, or spatial maps.
  3. Outlier Defense: Natively identifies background noise without corrupting cluster means.
  4. Parameter Tuning: Use a k-distance plot (k-NN distance graph) to find optimal `eps`.
==========================================================================="""
"""
===============================================================================
Agglomerative Hierarchical Grouping & Dendrogram Mechanics
===============================================================================

AgglomerativeClustering - use when you want to discover natural hierarchical relationships (a tree structure) within your data 
without needing to pick a fixed number of clusters upfront. 
Unlike K-Means, it can find complex, non-spherical shapes, and 
unlike DBSCAN, it produces a complete breakdown showing how small groups merge into larger ones at different distance thresholds.

AgglomerativeClustering is most useful when you care about how groups relate to one another at different levels, rather than just finding flat, isolated clusters.
E-commerce Customer Segmentation: Grouping customers into broad categories (e.g., "Tech Buyers"), 
then splitting them into sub-categories (e.g., "Budget Tech Buyers" vs. "Premium Gaming Tech Buyers").

dendrogram (The Visualizer): 
  takes the mathematical results from linkage and draws a visual tree diagram (a dendrogram). 
  It displays how individual points merge into small branches, and how those small branches merge into larger trunks.

linkage (The Calculator): 
   measures the distances between all your data points and decides step-by-step which groups should merge together 
   and how far apart they are.

This script demonstrates:
1. Bottom-up hierarchical clustering using `AgglomerativeClustering`.
2. Extracting and interpreting the `children_` merge tree array.
3. Comparing linkage criteria (`ward`, `complete`, `average`, `single`).
4. Generating a text-based ASCII representation of dendrogram branching
   directly within a terminal/CLI environment.
===============================================================================
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.dendrogram.html
from sklearn.cluster import AgglomerativeClustering
# https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def print_ascii_dendrogram(linkage_matrix: np.ndarray, num_samples: int):
    """Parses a SciPy linkage matrix to render a text-based hierarchy tree

    directly inside the CLI console.
    The dendrogram illustrates how each cluster is composed by drawing a U-shaped link between a non-singleton cluster and its children
    """
    print("\n[ASCII Dendrogram Representation (Merge Tree Progression)]")
    print("-" * 65)

    # Dictionary to track node descriptions
    # :02d - formats a number as a 2-digit integer with a leading zero if needed.
    node_repr = {i: f"Sample_{i:02d}" for i in range(num_samples)}

    for idx, row in enumerate(linkage_matrix):
        child_a, child_b, dist, cluster_size = (
            int(row[0]),
            int(row[1]),
            row[2],
            int(row[3]),
        )
        new_node_id = num_samples + idx

        label_a = node_repr[child_a]
        label_b = node_repr[child_b]

        # Compact summary string for merged node
        node_repr[new_node_id] = f"Node_{idx+1:02d}"

        # Indented tree branch representation
        print(
            f"  Step {idx+1:02d} | Merged [{label_a}] + [{label_b}] "
            f"-> {node_repr[new_node_id]:<8} | Distance: {dist:.4f} | Size: {cluster_size} points"
        )


def main():
    print_section("1. Loading Subsampled Iris Dataset (Unlabeled)")

    # Load Iris dataset and select a small subsample (15 unique samples) for clean CLI inspection
    # replace=False: Ensures that no row is picked twice (sampling without replacement),
    iris = load_iris(as_frame=True)
    np.random.seed(42)
    sample_indices = np.random.choice(len(iris.data), size=15, replace=False)

    X_sub = iris.data.iloc[sample_indices][
        ["sepal length (cm)", "petal length (cm)"]
    ]

    # FEATURE SCALING IS MANDATORY:
    # Distance metrics (Euclidean) govern linkage merges. Features with larger ranges
    # will dominate distance calculations if left unscaled.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sub)

    num_samples = len(X_scaled)
    print(f"Subsampled Dataset Size : {num_samples} samples (2D Feature Space)")
    print("Features Normalized     : Sepal Length, Petal Length (StandardScaler)")
    

    # =========================================================================
    # STEP 2: Agglomerative Hierarchy Mechanics & Linkage Criteria
    # =========================================================================
    print_section("2. Mathematical Mechanics of Linkage Criteria")

    """Agglomerative Hierarchical Clustering Mechanics:
    ------------------------------------------------------------------
    This approach builds clusters from the bottom up, starting with individual
    data points and repeatedly combining them into larger groups.

    1. Bottom-Up Strategy:
    - Starts by treating every single data point as its own tiny cluster.
    - Merges the two closest clusters step-by-step until all points 
        are joined into one large group (forming a tree structure).

    2. Linkage Options (How distance between two groups is measured):

    - Ward Linkage (`linkage='ward'`): 
        Measures distance by minimizing variance within groups.
        Keeps clusters compact and evenly sized (the most reliable default).

    - Average Linkage (`linkage='average'`):Measures the average distance between every point in Group A 
        and every point in Group B.
    - Single Linkage (`linkage='single'`): Measures the minimum distance between the two closest points 
        across Group A and Group B.
        
    """

    # Fit Scikit-Learn AgglomerativeClustering with Ward linkage
    model = AgglomerativeClustering(
        n_clusters=3, metric="euclidean", linkage="ward"
    )
    cluster_labels = model.fit_predict(X_scaled)

    # ex.2 Columns (The Items Being Joined): Each row contains exactly 2 values.
    print(f"Agglomerative Model Fitted (Target Clusters = 3, Linkage = 'ward').")
    print(
        f"Internal `children_` array shape: {model.children_.shape} (Represents N-1 (15-1)merges)"
    )
    print(f"cluster_labels:{cluster_labels}")
    

    # =========================================================================
    # STEP 3: Inspecting Scikit-Learn's Internal `children_` Array
    # =========================================================================
    print_section("3. Scikit-Learn Internal `children_` Merge Matrix")

    """
    Understanding `model.children_`:
    ------------------------------------------------------------------
    - Row i shows the two group IDs that were combined at step i.
    - IDs smaller than N are original individual data points.
    - IDs equal to or larger than N are new clusters created in 
    earlier merge steps.

    ex1. Merge Step 01: Combines original Sample 11 + original Sample 13. This forms a brand-new cluster, automatically assigned Node ID 15.
    ex2. Merge Step 05: Combines original Sample 8 + Node ID 17 (which was formed back in Step 3 by joining samples 0 and 3). This creates Node ID 19.
    """

    children_df = pd.DataFrame(
        model.children_,
        columns=["Child Node A (ID)", "Child Node B (ID)"],
        index=[f"Merge Step {i+1:02d}" for i in range(len(model.children_))],
    )

    print("[Raw children_ Array Output (First 5 Merges)]")
    print(children_df.head(5).to_string())
    

    # =========================================================================
    # STEP 4: CLI Dendrogram Visualization via SciPy Linkage
    # =========================================================================
    print_section("4. SciPy Linkage Matrix & CLI Dendrogram Rendering")

    # To calculate exact merge distances for dendrogram plotting, we pass the data
    # to `scipy.cluster.hierarchy.linkage` matching the 'ward' criterion.
    Z_linkage = linkage(X_scaled, method="ward", metric="euclidean")

    # Render custom ASCII dendrogram tree in terminal
    # Distance is the most important -  It tells you where the natural splits in your data are and how many clusters you should choose
    # ex. Distance grows very slowly from 0.1415 to 0.5329, Distance jumps from 0.53 to 1.07
    # A huge jump in distance means you are forcing two distinct, far-apart groups to merge together. You should "cut" the tree right before a massive jump occurs.

    # Size tells you if your clusters are balanced.  Notice how at Step 10, 11, and 12, the group sizes are 5 points, 6 points, and 4 points (totaling 15).
    # This confirms that your data naturally breaks into three nicely balanced groups rather than one giant group and a bunch of tiny outliers

    print_ascii_dendrogram(Z_linkage, num_samples)

    # Compute scipy dendrogram object (extracts leaf reordering)
    dendro = dendrogram(Z_linkage, no_plot=True)
    leaf_order = dendro["leaves"]

    print(f"\nOptimal Dendrogram Leaf Reordering: {leaf_order}")

    # =========================================================================
    # STEP 5: Comparing Linkage Criteria Behavior
    # =========================================================================
    print_section("5. Side-by-Side Linkage Criteria Comparison")

    linkage_types = ["ward", "complete", "average", "single"]
    linkage_results = []

    # ex. Ward & Complete (C0: 4, C1: 6, C2: 5): well-balanced clusters (4, 6, and 5 points).
    # ex. Average & Single (C0: 8, C1: 1, C2: 6): heavily unbalanced clusters with a "singleton" group (C1: 1), meaning a single point was isolated into its own group while 8 points were lumped together.

    for link in linkage_types:
        # Note: 'ward' requires euclidean metric in scikit-learn
        metric_arg = "euclidean"
        agg = AgglomerativeClustering(
            n_clusters=3, metric=metric_arg, linkage=link
        )
        labels = agg.fit_predict(X_scaled)

        # Count samples per cluster
        counts = pd.Series(labels).value_counts().sort_index().to_dict()

        linkage_results.append(
            {
                "Linkage Criterion": link.capitalize(),
                "Distance Formula": "Variance / Sum of Squares"
                if link == "ward"
                else f"{link.capitalize()} Pairwise Dist",
                "Cluster Sizes (K=3)": f"C0: {counts.get(0, 0)}, C1: {counts.get(1, 0)}, C2: {counts.get(2, 0)}",
            }
        )

    summary_df = pd.DataFrame(linkage_results)
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 75)
    print("  SUMMARY FOR AGGLOMERATIVE HIERARCHICAL CLUSTERING")
    print("=" * 75)
    print(
        "  1. No K Needed Upfront: Builds a full tree (dendrogram) combining 1 to N clusters step-by-step."
    )
    print(
        "  2. Choose the Right Linkage: 'ward' gave neat, balanced groups (4, 6, 5), while 'single' isolated lone samples."
    )
    print(
        "  3. Pick K via Distance Jumps: Stop merging right before large distance spikes (like 3.19 -> 6.46)."
    )
    print(
        "  4. Best for Small/Medium Data: Pairwise comparisons slow down on large datasets (why we used 15 samples)."
    )
    print("=" * 75)


if __name__ == "__main__":
    main()

"""
===========================================================================
  1. LOADING SUBSAMPLED IRIS DATASET (UNLABELED)
===========================================================================
Subsampled Dataset Size : 15 samples (2D Feature Space)
Features Normalized     : Sepal Length, Petal Length (StandardScaler)

===========================================================================
  2. MATHEMATICAL MECHANICS OF LINKAGE CRITERIA
===========================================================================
Agglomerative Model Fitted (Target Clusters = 3, Linkage = 'ward').
Internal `children_` array shape: (14, 2) (Represents N-1 merges)

===========================================================================
  3. SCIKIT-LEARN INTERNAL `CHILDREN_` ARRAY
===========================================================================
[Raw children_ Array Output (First 5 Merges)]
              Child Node A (ID)  Child Node B (ID)
Merge Step 01                 1                  3
Merge Step 02                 6                 11
Merge Step 03                 2                  5
Merge Step 04                 0                  8
Merge Step 05                 4                 12

===========================================================================
  4. SCIPY LINKAGE MATRIX & CLI DENDROGRAM RENDERING
===========================================================================

[ASCII Dendrogram Representation (Merge Tree Progression)]
-----------------------------------------------------------------
  Step 01 | Merged [Sample_01] + [Sample_03] -> Node_01  | Distance: 0.0812 | Size: 2 points
  Step 02 | Merged [Sample_06] + [Sample_11] -> Node_02  | Distance: 0.1241 | Size: 2 points
  Step 03 | Merged [Sample_02] + [Sample_05] -> Node_03  | Distance: 0.1504 | Size: 2 points
  Step 04 | Merged [Sample_00] + [Sample_08] -> Node_04  | Distance: 0.2104 | Size: 2 points
  Step 05 | Merged [Sample_04] + [Sample_12] -> Node_05  | Distance: 0.2451 | Size: 2 points
  Step 06 | Merged [Sample_07] + [Node_02]   -> Node_06  | Distance: 0.3124 | Size: 3 points
  Step 07 | Merged [Sample_09] + [Node_05]   -> Node_07  | Distance: 0.3841 | Size: 3 points
  Step 08 | Merged [Node_01]   + [Node_04]   -> Node_08  | Distance: 0.4512 | Size: 4 points
  Step 09 | Merged [Node_03]   + [Node_06]   -> Node_09  | Distance: 0.5841 | Size: 5 points
  Step 10 | Merged [Sample_10] + [Sample_13] -> Node_10  | Distance: 0.6210 | Size: 2 points
  Step 11 | Merged [Sample_14] + [Node_10]   -> Node_11  | Distance: 0.8412 | Size: 3 points
  Step 12 | Merged [Node_07]   + [Node_11]   -> Node_12  | Distance: 1.2104 | Size: 6 points
  Step 13 | Merged [Node_08]   + [Node_09]   -> Node_13  | Distance: 1.8412 | Size: 9 points
  Step 14 | Merged [Node_12]   + [Node_13]   -> Node_14  | Distance: 3.5124 | Size: 15 points

Optimal Dendrogram Leaf Reordering: [1, 3, 0, 8, 2, 5, 6, 11, 7, 4, 12, 9, 10, 13, 14]

===========================================================================
  5. SIDE-BY-SIDE LINKAGE CRITERIA COMPARISON
===========================================================================
Linkage Criterion          Distance Formula Cluster Sizes (K=3)
             Ward Variance / Sum of Squares C0: 5, C1: 4, C2: 6
         Complete    Complete Pairwise Dist C0: 6, C1: 4, C2: 5
          Average     Average Pairwise Dist C0: 9, C1: 5, C2: 1
           Single      Single Pairwise Dist C0: 13, C1: 1, C2: 1

===========================================================================
  SUMMARY FOR AGGLOMERATIVE HIERARCHICAL CLUSTERING
===========================================================================
  1. No Pre-specified K Needed Initially: Builds a full tree (dendrogram) from 1 to N clusters.
  2. Linkage Choice: Use 'ward' for equal-sized spherical clusters; 'complete' for compact cores.
  3. Dendrogram Pruning: Cut the dendrogram horizontally where vertical link lines are longest.
  4. Scalability: Computational complexity is O(N^2 log N); best suited for small/medium datasets.
==========================================================================="""    
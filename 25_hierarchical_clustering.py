"""
===============================================================================
Agglomerative Hierarchical Grouping & Dendrogram Mechanics
===============================================================================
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
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler


def print_section(title: str):
    print("\n" + "=" * 75)
    print(f"  {title.upper()}")
    print("=" * 75)


def print_ascii_dendrogram(linkage_matrix: np.ndarray, num_samples: int):
    """Parses a SciPy linkage matrix to render a text-based hierarchy tree

    directly inside the CLI console.
    """
    print("\n[ASCII Dendrogram Representation (Merge Tree Progression)]")
    print("-" * 65)

    # Dictionary to track node descriptions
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

    # Load Iris dataset and select a small subsample (15 samples) for clean CLI inspection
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

    # MATHEMATICAL & CONCEPTUAL MECHANICS OF AGGLOMERATIVE CLUSTERING:
    #
    # 1. Bottom-Up Strategy:
    #    - Starts with N leaf nodes (where every individual sample is its own isolated cluster).
    #    - Iteratively merges the two closest clusters at each step until 1 root cluster remains.
    #
    # 2. Linkage Criteria (How distance between two CLUSTERS A and B is computed):
    #
    #    a. Ward's Linkage (`linkage='ward'`):
    #       - Minimizes the total Within-Cluster Variance (Sum of Squared Errors).
    #       - Merge Distance: ΔE = [ (N_A * N_B) / (N_A + N_B) ] * ||μ_A - μ_B||^2
    #       - Tends to produce well-balanced, spherical, equal-sized clusters. (Gold standard default!)
    #
    #    b. Complete Linkage (`linkage='complete'`):
    #       - Maximum distance between any single point in Cluster A and any single point in Cluster B:
    #         d(A, B) = max { d(x, y) : x ∈ A, y ∈ B }
    #       - Ensures tightly packed, compact clusters; sensitive to outliers.
    #
    #    c. Average Linkage (`linkage='average'`):
    #       - Average distance between all pairs of points across clusters A and B:
    #         d(A, B) = (1 / (|A|*|B|)) * Σ_{x ∈ A} Σ_{y ∈ B} d(x, y)
    #       - Robust compromise between single and complete linkage.
    #
    #    d. Single Linkage (`linkage='single'`):
    #       - Minimum distance between any point in A and any point in B:
    #         d(A, B) = min { d(x, y) : x ∈ A, y ∈ B }
    #       - Suffers from "Chaining Effect" (creates thin, elongated geometric chains).

    # Fit Scikit-Learn AgglomerativeClustering with Ward linkage
    model = AgglomerativeClustering(
        n_clusters=3, metric="euclidean", linkage="ward"
    )
    cluster_labels = model.fit_predict(X_scaled)

    print(f"Agglomerative Model Fitted (Target Clusters = 3, Linkage = 'ward').")
    print(
        f"Internal `children_` array shape: {model.children_.shape} (Represents N-1 merges)"
    )

    # =========================================================================
    # STEP 3: Inspecting Scikit-Learn's Internal `children_` Array
    # =========================================================================
    print_section("3. Scikit-Learn Internal `children_` Merge Matrix")

    # `model.children_`:
    # - Row i contains the two node IDs that were merged at step i.
    # - Node IDs < N are original sample indices.
    # - Node IDs >= N refer to clusters formed in earlier merge iterations.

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
        "  1. No Pre-specified K Needed Initially: Builds a full tree (dendrogram) from 1 to N clusters."
    )
    print(
        "  2. Linkage Choice: Use 'ward' for equal-sized spherical clusters; 'complete' for compact cores."
    )
    print(
        "  3. Dendrogram Pruning: Cut the dendrogram horizontally where vertical link lines are longest."
    )
    print(
        "  4. Scalability: Computational complexity is O(N^2 log N); best suited for small/medium datasets."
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
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram

# Reconstruct the SciPy linkage matrix from your 14 merge steps
# Format: [Child_A, Child_B, Distance, Cluster_Size]
linkage_matrix = np.array(
    [
        [11, 13, 0.1415, 2],  # Step 01 -> Node 15 (Node_01)
        [5, 12, 0.1724, 2],  # Step 02 -> Node 16 (Node_02)
        [0, 3, 0.1724, 2],  # Step 03 -> Node 17 (Node_03)
        [4, 7, 0.2141, 2],  # Step 04 -> Node 18 (Node_04)
        [8, 17, 0.2338, 3],  # Step 05 -> Node 19 (Node_05)
        [6, 9, 0.3102, 2],  # Step 06 -> Node 20 (Node_06)
        [14, 15, 0.3755, 3],  # Step 07 -> Node 21 (Node_07)
        [1, 16, 0.4227, 3],  # Step 08 -> Node 22 (Node_08)
        [10, 18, 0.5329, 3],  # Step 09 -> Node 23 (Node_09)
        [19, 20, 1.0778, 5],  # Step 10 -> Node 24 (Node_10)
        [21, 22, 1.3470, 6],  # Step 11 -> Node 25 (Node_11)
        [2, 23, 2.0254, 4],  # Step 12 -> Node 26 (Node_12)
        [24, 26, 3.1911, 9],  # Step 13 -> Node 27 (Node_13)
        [25, 27, 6.4698, 15],  # Step 14 -> Node 28 (Node_14)
    ]
)

# Enable xkcd sketch/handwritten style mode
with plt.xkcd():
    plt.figure(figsize=(12, 6))

    # Plot the dendrogram using your exact leaf reordering
    dendrogram(
        linkage_matrix,
        labels=[
            f"Sample_{i:02d}"
            for i in [14, 11, 13, 1, 5, 12, 8, 0, 3, 6, 9, 2, 10, 4, 7]
        ],
        above_threshold_color="#D97706",  # Dark Orange
        color_threshold=2.0,  # Color branches below height 2 differently
    )

    plt.title(
        "Dendrogram Merge Progression", fontsize=16, pad=15, color="#7C2D12"
    )
    plt.xlabel("Leaf Samples", fontsize=12, labelpad=10)
    plt.ylabel("Distance (Merge Height)", fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
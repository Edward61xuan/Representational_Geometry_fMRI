"""
Part 1 of Cluster Pipeline: Geometry Characteristics & Clustering.

REQUIRED INPUTS:
1. Geometry data (Entropy, Curvature) for each checkpoint in CHECKPOINT_LIST.
   Path: defined in cluster_config.GEOMETRY_TEMPLATE
   (e.g., analysis/checkpoints/geometry_model={model}_ckpt={checkpoint}.pkl)
   OR fallback to old per-layer format.

OUTPUTS:
1. Cluster labels saved as 'cluster_labels_{model}.npy' in the output directory.
2. Plots:
   - checkpoint_curves_with_cluster.png
   - cluster_characteristics_curvature.png
   - heatmap_entropy_checkpoints_layers.png
   - heatmap_curvature_checkpoints_layers.png
3. Console output:
   - Cluster labels
   - Bootstrap stability scores
   - LOCO stability scores
"""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from cluster_config import (
    MODEL, LAYERS, CHECKPOINT_LIST, 
    KMEANS_N_CLUSTERS, KMEANS_RANDOM_STATE,
    BOOTSTRAP_N_BOOT, BOOTSTRAP_SEED,
    get_cluster_outpath
)
from cluster_utils import (
    load_checkpoint_metrics,
    plot_heatmap_checkpoints_layer_geometry,
    plot_checkpoint_curves_with_clusters,
    plot_cluster_characteristics,
    cluster_bootstrap_stability,
    cluster_loco_stability,
    quantify_layer_heterogeneity,
    quantify_cluster_difference
)

def main():
    print(f"--- [Fig1] Processing Cluster Geometry for {MODEL} ---")

    # 1. Load Data
    all_entropy = []
    all_curv = []

    for ckpt in CHECKPOINT_LIST:
        e, c = load_checkpoint_metrics(MODEL, ckpt)
        # Handle missing data if necessary, here assuming we have it or None
        if e is None or c is None:
            print(f"[WARN] Geometry missing for checkpoint {ckpt}, filling NaNs")
            e = np.full(LAYERS, np.nan)
            c = np.full(LAYERS, np.nan)
            
        all_entropy.append(e)
        all_curv.append(c)

    all_entropy = np.array(all_entropy)      # (C, L)
    all_curv = np.array(all_curv)            # (C, L)

    # 2. Plot Heatmaps
    try:
        plot_heatmap_checkpoints_layer_geometry(all_entropy, all_curv, CHECKPOINT_LIST, MODEL)
    except Exception as e:
        print(f"[WARN] plot_heatmap_checkpoints_layer_geometry failed: {e}")

    # 3. Clustering
    # Feature construction: Stack, Transpose to (L, C, 2), then reshape to (L, C*2)
    feat = np.stack([all_entropy, all_curv], axis=-1)
    feat = np.transpose(feat, (1, 0, 2))
    feat = feat.reshape(LAYERS, -1)

    # Simple imputation for NaN if any (though usually we expect full data)
    if np.isnan(feat).any():
        print("[WARN] NaNs in clustering features. Filling with 0 (check your data).")
        feat = np.nan_to_num(feat)

    kmeans = KMeans(n_clusters=KMEANS_N_CLUSTERS, random_state=KMEANS_RANDOM_STATE)
    layer_cluster_labels = kmeans.fit_predict(feat)

    print("Cluster labels:", layer_cluster_labels)
    
    # SAVE LABELS
    save_path = get_cluster_outpath(MODEL, f"cluster_labels_{MODEL}.npy")
    np.save(save_path, layer_cluster_labels)
    print(f"[INFO] Cluster labels saved to {save_path}")

    # 4. Plot Clustering Results
    plot_checkpoint_curves_with_clusters(all_entropy, all_curv, CHECKPOINT_LIST, layer_cluster_labels, MODEL)
    plot_cluster_characteristics(all_entropy, all_curv, layer_cluster_labels, CHECKPOINT_LIST, MODEL)

    # 5. Stability Tests
    # Bootstrap
    cluster_bootstrap_stability(
        all_entropy, all_curv, layer_cluster_labels, 
        n_boot=BOOTSTRAP_N_BOOT, seed=BOOTSTRAP_SEED
    )
    # LOCO
    cluster_loco_stability(all_entropy, all_curv, layer_cluster_labels)

    # 6. Additional Statistics for Draft
    print("\n===== STAT-i: Layer Heterogeneity (Early vs Late) =====")
    # Early: <= 1000, Late: >= 2000
    hetero_stats = quantify_layer_heterogeneity(all_entropy, all_curv, CHECKPOINT_LIST, early_threshold=1000, late_threshold=2000)
    for k, v in hetero_stats.items():
        if v:
            print(f"[{k}] Mean IQR Early: {v['mean_early']:.4f}, Late: {v['mean_late']:.4f}, Diff: {v['diff']:.4f}, p-val: {v['p_val']:.4f}")
        else:
            print(f"[{k}] No sufficient data.")

    print("\n===== STAT-ii-a: Cluster 0 vs Cluster 1 Difference =====")
    cluster_diff_stats = quantify_cluster_difference(all_entropy, all_curv, layer_cluster_labels, CHECKPOINT_LIST)
    for k, v in cluster_diff_stats.items():
        print(f"[{k}] Mean Cohen's d (C1 - C0): {v['mean_cohen_d']:.4f}, Frac Significant Checkpoints: {v['frac_sig']:.4f}")

if __name__ == "__main__":
    main()

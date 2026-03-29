"""
Part 2 of Cluster Pipeline: fMRI Fit Analysis.

REQUIRED INPUTS:
1. Cluster labels from Fig1 (cluster_labels_{model}.npy).
   Path: output of fig1 script.
2. fMRI fit data (CV scores) for each checkpoint.
   Path: defined in cluster_config.FMRI_FIT_FILE_TEMPLATE / subdir structure.

OUTPUTS:
1. Statistics CSVs:
   - roi_module_interaction_overall.csv / per_roi.csv
   - roi_emergence_steps.csv
   - roi_changepoint_deltaF.csv
   - roi_early_reversal.csv
   - roi_temporal_fluctuation.csv
2. Plots:
   - fmri_cluster_timecourses_all_rois.png
   - fmri_cluster_timecourse_diff_all_rois.png
   - fig5_heatmap_{roi}.png
"""
import os
import numpy as np
import pandas as pd

from cluster_config import (
    MODEL, LAYERS, CHECKPOINT_LIST, ROIs,
    EMERGENCE_LATE_K, EMERGENCE_ALPHA, EMERGENCE_MIN_CONSECUTIVE,
    PERMUTATION_N_PERM, PERMUTATION_SEED, PERMUTATION_MIN_SIZE, FDR_ALPHA,
    get_cluster_outpath
)
from cluster_utils import (
    load_fmri_fit,
    aggregate_cluster_fmri_scores,
    roi_module_interaction_on_score,
    compute_emergence_step_plateau,
    changepoint_test_deltaF,
    test_early_reversal,
    compute_temporal_fluctuation,
    plot_fmri_cluster_timecourses,
    plot_fmri_cluster_timecourses_diff,
    plot_fig5_heatmap
)
def shorten_roi_label(roi_name):
    """
    将 ROI 全称转换为简称用于绘图。
    例如: 'lang_LH_AntTemp' -> 'AntTemp'
    """
    if isinstance(roi_name, str):
        return roi_name.split('_')[-1]
    return str(roi_name)


def main():
    print(f"--- [Fig2] Processing Cluster fMRI Fit for {MODEL} ---")

    # 1. Load Cluster Labels
    labels_path = get_cluster_outpath(MODEL, f"cluster_labels_{MODEL}.npy")
    if not os.path.exists(labels_path):
        print(f"[ERROR] Cluster labels not found at {labels_path}. Run Fig1 script first.")
        return
    
    layer_cluster_labels = np.load(labels_path)
    print(f"[INFO] Loaded cluster labels from {labels_path}")
    print("Labels:", layer_cluster_labels)

    # 2. Load fMRI Fit Data
    print("[INFO] Loading fMRI fit data...")
    fmri_list = []
    for ckpt in CHECKPOINT_LIST:
        # Load returns (n_roi, n_layers), transpose to (layers, rois) for stacking
        fmri_ckpt = load_fmri_fit(MODEL, ckpt, ROIs)
        fmri_list.append(fmri_ckpt.T)

    # Stack to (C, L, R)
    fmri_all = np.stack(fmri_list, axis=0)
    
    # 3. Aggregate Cluster Scores (Means over layers)
    cluster_mean_scores, cluster_std_scores = aggregate_cluster_fmri_scores(
        fmri_all,
        layer_cluster_labels,
        CHECKPOINT_LIST,
        ROIs,
    )

    # 4. ROI x Module Interaction
    overall_path = get_cluster_outpath(MODEL, "roi_module_interaction.csv") 
    
    overall_df, per_roi_df = roi_module_interaction_on_score(
        cluster_mean_scores,
        CHECKPOINT_LIST,
        ROIs,
        out_csv_path=overall_path,
        alpha_fdr=FDR_ALPHA
    )
    
    print("\n===== ROI x Module interaction (overall) =====")
    print(overall_df)
    print("\n===== Per-ROI delta(t)=C0-C1 t-test & Trend Stats =====")
    print(per_roi_df)

    # 5. Emergence Step
    emerg_df = compute_emergence_step_plateau(
        cluster_mean_scores,
        CHECKPOINT_LIST,
        ROIs,
        late_k=EMERGENCE_LATE_K,
        alpha=EMERGENCE_ALPHA,
        min_consecutive=EMERGENCE_MIN_CONSECUTIVE
    )
    emerg_path = get_cluster_outpath(MODEL, "roi_emergence_steps.csv")
    emerg_df.to_csv(emerg_path, index=False)
    print("\n===== Emergence steps =====")
    print(emerg_df)

    # 6. Changepoint Test
    cp_df = changepoint_test_deltaF(
        cluster_mean_scores,
        CHECKPOINT_LIST,
        ROIs,
        min_size=PERMUTATION_MIN_SIZE,
        n_perm=PERMUTATION_N_PERM,
        seed=PERMUTATION_SEED,
        alpha_fdr=FDR_ALPHA
    )
    cp_path = get_cluster_outpath(MODEL, "roi_changepoint_deltaF.csv")
    cp_df.to_csv(cp_path, index=False)
    print("\n===== Change-point detection on Delta F =====")
    print(cp_df)

    # 7. Additional Tests: Early Reversal & Fluctuation
    print("\n===== Early Reversal Test (Frontal Focus) =====")
    early_rev_df = test_early_reversal(cluster_mean_scores, CHECKPOINT_LIST, ROIs, early_cutoff=64)
    early_path = get_cluster_outpath(MODEL, "roi_early_reversal.csv")
    early_rev_df.to_csv(early_path, index=False)
    print(early_rev_df)

    print("\n===== Temporal Fluctuation (MFG Focus) =====")
    fluct_df = compute_temporal_fluctuation(cluster_mean_scores, ROIs)
    fluct_path = get_cluster_outpath(MODEL, "roi_temporal_fluctuation.csv")
    fluct_df.to_csv(fluct_path, index=False)
    print(fluct_df)

    # 8. Plots
    plot_fmri_cluster_timecourses(cluster_mean_scores, CHECKPOINT_LIST, ROIs, MODEL)
    plot_fmri_cluster_timecourses_diff(cluster_mean_scores, cluster_std_scores, CHECKPOINT_LIST, ROIs, MODEL)
    plot_fig5_heatmap(fmri_all, layer_cluster_labels, CHECKPOINT_LIST, ROIs, MODEL)

if __name__ == "__main__":
    main()

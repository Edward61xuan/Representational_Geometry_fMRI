import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from scipy.stats import mannwhitneyu, pearsonr, ttest_1samp
import seaborn as sns

try:
    from statsmodels.stats.multitest import multipletests
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

try:
    import statsmodels.formula.api as smf
    HAS_SM = True
    import statsmodels.api as sm
except ImportError:
    HAS_SM = False

from cluster_config import (
    BASE_DIR, FMRI_BASE_DIR, LAYERS,
    GEOMETRY_TEMPLATE, FMRI_FIT_FILE_TEMPLATE,
    get_cluster_outpath
)

# ========================================================
#  Data Loading
# ========================================================

def load_checkpoint_metrics(model_name, checkpoint):
    """
    Load geometry metrics (Entropy, Curvature) for a given model and checkpoint.
    """
    # 1) Try NEW FORMAT (single geometry file)
    param_dict = {"model": model_name, "checkpoint": checkpoint}
    fname = GEOMETRY_TEMPLATE.format(**param_dict)
    new_path = os.path.join(BASE_DIR, "checkpoints", fname)
    
    if os.path.exists(new_path):
        print(f"[INFO] Loading geometry file: {new_path}")
        data = pd.read_pickle(new_path)
        return np.array(data["entropy"]), np.array(data["curvature"])

    # 2) Fall back to OLD FORMAT (per-layer files)
    print(f"[INFO] File not found: {new_path}. Falling back to OLD per-layer geometry format...")
    return None, None

def load_fmri_fit(model_name, checkpoint, rois):
    """
    Load fMRI fit results (CV scores).
    Returns: shape (n_roi, n_layers)
    """
    subdir_name = f"{model_name}_ckpt{checkpoint}_sentembed-last-tok"
    base_dir = os.path.join(FMRI_BASE_DIR, "checkpoints", subdir_name)

    results = np.full((len(rois), LAYERS), np.nan)

    for layer in range(LAYERS):
        fname = FMRI_FIT_FILE_TEMPLATE.format(layer=layer)
        full_path = os.path.join(base_dir, fname)

        if not os.path.exists(full_path):
            continue

        try:
            df = pd.read_pickle(full_path)
            if isinstance(df, pd.DataFrame) and "CV_score_mean" in df.columns:
                 scores = df["CV_score_mean"]
            elif isinstance(df, pd.Series):
                 scores = df
            else:
                 continue

            for i, roi in enumerate(rois):
                results[i, layer] = scores.get(roi, np.nan)
        except Exception as e:
            print(f"[FMRI ERROR] Cannot load {full_path}: {e}")

    return results

# ========================================================
#  Clustering & Stability
# ========================================================

def align_clusters(new_labels, original_labels):
    agree_no_flip = np.sum(new_labels == original_labels)
    flipped = 1 - new_labels
    agree_flip = np.sum(flipped == original_labels)
    return flipped if agree_flip > agree_no_flip else new_labels

def cluster_bootstrap_stability(all_entropy, all_curv, layer_cluster_labels, n_boot=200, seed=42):
    np.random.seed(seed)
    C, L = all_entropy.shape
    stability_counts = np.zeros(L)

    for b in range(n_boot):
        idx = np.random.choice(C, C, replace=True)
        entropy_bs = all_entropy[idx]
        curv_bs = all_curv[idx]

        feat_bs = np.stack([entropy_bs, curv_bs], axis=-1).transpose(1, 0, 2).reshape(L, -1)
        
        km = KMeans(n_clusters=2, random_state=b)
        new_labels = km.fit_predict(feat_bs)
        aligned = align_clusters(new_labels, layer_cluster_labels)
        stability_counts += (aligned == layer_cluster_labels)

    stability_scores = stability_counts / n_boot
    print("\n===== Bootstrap Cluster Stability =====")
    for i, s in enumerate(stability_scores):
        print(f"Layer {i}: stability = {s:.3f}")
    return stability_scores

def cluster_loco_stability(all_entropy, all_curv, layer_cluster_labels):
    C, L = all_entropy.shape
    match_counts = np.zeros(L)

    for rm in range(C):
        keep_idx = [i for i in range(C) if i != rm]
        entropy_rm = all_entropy[keep_idx]
        curv_rm = all_curv[keep_idx]

        feat_rm = np.stack([entropy_rm, curv_rm], axis=-1).transpose(1, 0, 2).reshape(L, -1)
        
        km = KMeans(n_clusters=2, random_state=rm)
        labels_rm = km.fit_predict(feat_rm)
        aligned = align_clusters(labels_rm, layer_cluster_labels)
        match_counts += (aligned == layer_cluster_labels)

    stability_scores = match_counts / C
    print("\n===== Leave-One-Checkpoint-Out Stability =====")
    for i, s in enumerate(stability_scores):
        print(f"Layer {i}: LOCO stability = {s:.3f}")
    return stability_scores

# ========================================================
#  Plotting Characteristics
# ========================================================

def shorten_roi_label(roi_name):
    if isinstance(roi_name, str):
        return roi_name.split('_')[-1]
    return str(roi_name)

def plot_checkpoint_curves_with_clusters(entropy_list, curvature_list, checkpoint_list, layer_cluster_labels, model):
    num_cp = len(checkpoint_list)
    L = len(layer_cluster_labels)
    n_cols = 4
    n_rows = int(np.ceil(num_cp / n_cols))

    markers = {0: "o", 1: "x"}
    colors = {"entropy": "blue", "curvature": "red"}

    plt.figure(figsize=(4*n_cols, 3*n_rows))

    for idx, ckpt in enumerate(checkpoint_list):
        entropy = entropy_list[idx]
        curvature = curvature_list[idx]
        layers = np.arange(len(entropy))
        layers_rel = layers.astype(float) / float(L)

        plt.subplot(n_rows, n_cols, idx+1)
        plt.plot(layers_rel, entropy, color=colors["entropy"], label="Entropy", lw=1.7)
        plt.plot(layers_rel, curvature, color=colors["curvature"], label="Curvature", lw=1.7)

        for layer in layers:
            clu = layer_cluster_labels[layer]
            layer_rel = float(layer) / float(L)
            plt.scatter(layer_rel, entropy[layer], marker=markers[clu], color=colors["entropy"], s=25, alpha=0.8)
            plt.scatter(layer_rel, curvature[layer], marker=markers[clu], color=colors["curvature"], s=25, alpha=0.8)

        plt.title(f"Checkpoint {ckpt}")
        plt.xlabel("Relative Layer")
        plt.ylabel("Score")
        plt.grid(True, linestyle="--", alpha=0.4)
        
        if idx == 0:
            cluster_handles = [
                plt.Line2D([0], [0], marker="o", color="black", linestyle="none", label="Low"),
                plt.Line2D([0], [0], marker="x", color="black", linestyle="none", label="High"),
            ]
            handles, labels = plt.gca().get_legend_handles_labels()
            plt.legend(handles + cluster_handles, labels + ["Low", "High"], fontsize=8)

    plt.tight_layout()
    plt.savefig(get_cluster_outpath(model, "checkpoint_curves_with_cluster.png"))
    plt.close()

# def plot_cluster_characteristics(all_entropy, all_curv, layer_cluster_labels, checkpoint_list, model):
#     clusters = np.unique(layer_cluster_labels)
#     entropy_by_cluster = {c: np.nanmean(all_entropy[:, layer_cluster_labels == c], axis=1) for c in clusters}
#     curv_by_cluster = {c: np.nanmean(all_curv[:, layer_cluster_labels == c], axis=1) for c in clusters}
    
#     entropy_diff = entropy_by_cluster[1] - entropy_by_cluster[0]
#     curv_diff = curv_by_cluster[1] - curv_by_cluster[0]
#     x = np.array(checkpoint_list)
    
#     plt.figure(figsize=(14, 8)) 
    
#     # Entropy
#     ax1 = plt.subplot(2, 1, 1)
#     ln1_0 = ax1.plot(x, entropy_by_cluster[0], color="blue", lw=2.5, label="Low", marker='o')
#     ln1_1 = ax1.plot(x, entropy_by_cluster[1], color="red", lw=2.5, label="High", marker='s')
#     ax1.set_ylabel("Entropy (Modules)", fontsize=14)
#     ax1_diff = ax1.twinx()
#     ln1_d = ax1_diff.plot(x, entropy_diff, color="orange", lw=2.5, label="Diff (High - Low)", marker='^')
#     ax1_diff.set_ylabel("Entropy Difference", fontsize=14, color="orange")
    
#     ax1.set_xscale('log')
#     ax1.set_xticks(x)
#     ax1.get_xaxis().set_major_formatter(ScalarFormatter())
#     ax1.legend(loc="upper left")
    
#     # Curvature
#     ax2 = plt.subplot(2, 1, 2)
#     line1 = ax2.plot(x, curv_by_cluster[0], color="blue", lw=2.5, label="Cluster 0", marker='o')
#     line2 = ax2.plot(x, curv_by_cluster[1], color="red", lw=2.5, label="Cluster 1", marker='s')
#     ax2.set_ylabel("Curvature (Modules)", fontsize=14)
#     ax2_diff = ax2.twinx() 
#     line3 = ax2_diff.plot(x, curv_diff, color="orange", lw=2.5, label="Diff (High - Low)", marker='^')
#     ax2_diff.set_ylabel("Curvature Difference", fontsize=14, color="orange")
    
#     ax2.set_xscale('log')
#     ax2.set_xticks(x)
#     ax2.set_xticklabels([str(cp) for cp in x], rotation=90)
#     ax2.legend(loc="upper right")
    
#     plt.tight_layout()
#     plt.savefig(get_cluster_outpath(model, "cluster_characteristics.png"))
#     plt.close()

def plot_cluster_characteristics(all_entropy, all_curv, layer_cluster_labels, checkpoint_list, model):
    clusters = np.unique(layer_cluster_labels)
    entropy_by_cluster = {c: np.nanmean(all_entropy[:, layer_cluster_labels == c], axis=1) for c in clusters}
    curv_by_cluster = {c: np.nanmean(all_curv[:, layer_cluster_labels == c], axis=1) for c in clusters}
    
    entropy_diff = entropy_by_cluster[1] - entropy_by_cluster[0]
    curv_diff = curv_by_cluster[1] - curv_by_cluster[0]
    
    # 【修改点1】：生成等间距的索引作为 x 轴坐标
    # 原始: x = np.array(checkpoint_list)
    x_indices = np.arange(len(checkpoint_list)) 
    
    plt.figure(figsize=(12, 8)) 
    
    # --- Entropy ---
    ax1 = plt.subplot(2, 1, 1)
    # 【修改点2】：绘图时使用 x_indices
    ln1_0 = ax1.plot(x_indices, entropy_by_cluster[0], color="blue", lw=2.5, label="Low", marker='o')
    ln1_1 = ax1.plot(x_indices, entropy_by_cluster[1], color="red", lw=2.5, label="High", marker='s')
    ax1.set_ylabel("Entropy (Modules)", fontsize=14)
    
    ax1_diff = ax1.twinx()
    ln1_d = ax1_diff.plot(x_indices, entropy_diff, color="orange", lw=2.5, label="Diff (High - Low)", marker='^')
    ax1_diff.set_ylabel("Entropy Difference", fontsize=14, color="orange")
    
    # 【修改点3】：去掉 log scale，手动设置标签
    # ax1.set_xscale('log')  <-- 删除这行
    ax1.set_xticks(x_indices)
    # 如果上面太挤，可以每隔几个显示一个，或者像下面这样全部显示但根据情况旋转
    ax1.set_xticklabels([str(cp) for cp in checkpoint_list], rotation=45) 
    # ax1.get_xaxis().set_major_formatter(ScalarFormatter()) <-- 删除这行，因为我们现在用字符串标签了
    ax1.legend(loc="upper left")
    ax1.grid(True, axis='x', linestyle='--', alpha=0.5) # 建议加上网格线辅助对齐
    
    # --- Curvature ---
    ax2 = plt.subplot(2, 1, 2)
    line1 = ax2.plot(x_indices, curv_by_cluster[0], color="blue", lw=2.5, label="Low", marker='o')
    line2 = ax2.plot(x_indices, curv_by_cluster[1], color="red", lw=2.5, label="High", marker='s')
    ax2.set_ylabel("Curvature (Modules)", fontsize=14)
    
    ax2_diff = ax2.twinx() 
    line3 = ax2_diff.plot(x_indices, curv_diff, color="orange", lw=2.5, label="Diff (High - Low)", marker='^')
    ax2_diff.set_ylabel("Curvature Difference", fontsize=14, color="orange")
    
    # 【修改点4】：同样去掉 log scale，设置标签
    # ax2.set_xscale('log') <-- 删除这行
    ax2.set_xticks(x_indices)
    ax2.set_xticklabels([str(cp) for cp in checkpoint_list], rotation=45) # 下面的图保持90度旋转比较好
    ax2.legend(loc="upper left")
    ax2.grid(True, axis='x', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(get_cluster_outpath(model, "cluster_characteristics.png"))
    plt.close()

def plot_heatmap_checkpoints_layer_geometry(all_entropy, all_curv, checkpoint_list, model):
    E_mat, V_mat = all_entropy.T, all_curv.T
    x_labels = [str(x) for x in checkpoint_list]

    for name, data, cmap in [("entropy", E_mat, "viridis"), ("curvature", V_mat, "magma")]:
        vmax = np.nanpercentile(data, 99) if np.any(~np.isnan(data)) else None
        vmin = np.nanpercentile(data, 1) if np.any(~np.isnan(data)) else None

        plt.figure(figsize=(12, max(4, data.shape[0] * 0.2)))
        ax = sns.heatmap(data, cmap=cmap, cbar_kws={'label': name.capitalize()}, vmin=vmin, vmax=vmax)
        ax.invert_yaxis()
        ax.set_xlabel('Checkpoint')
        ax.set_ylabel('Layer')
        ax.set_xticks(np.arange(len(x_labels)) + 0.5)
        ax.set_xticklabels(x_labels, rotation=45, fontsize=8)
        plt.title(f'{name.capitalize()} heatmap')
        plt.tight_layout()
        plt.savefig(get_cluster_outpath(model, f'heatmap_{name}_checkpoints_layers.png'))
        plt.close()

# ========================================================
#  Stats Functions
# ========================================================

def aggregate_cluster_fmri_scores(fmri_all, layer_cluster_labels, checkpoint_list, rois):
    C, L, R = fmri_all.shape
    clusters = np.unique(layer_cluster_labels)
    
    cluster_mean_scores = {clu: np.full((R, C), np.nan) for clu in clusters}
    cluster_std_scores = {clu: np.full((R, C), np.nan) for clu in clusters}

    for clu in clusters:
        layer_idx = np.where(layer_cluster_labels == clu)[0]
        sub_fmri = fmri_all[:, layer_idx, :]
        cluster_mean_scores[clu] = np.nanmean(sub_fmri, axis=1).T
        cluster_std_scores[clu] = np.nanstd(sub_fmri, axis=1).T
        
    return cluster_mean_scores, cluster_std_scores

def compute_emergence_step_plateau(cluster_mean_scores, checkpoint_list, rois, late_k, alpha, min_consecutive):
    n_ckpt = len(checkpoint_list)
    delta = cluster_mean_scores[0] - cluster_mean_scores[1]
    rows = []
    
    for r_idx, roi in enumerate(rois):
        d = delta[r_idx, :]
        tail = d[~np.isnan(d)][-late_k:]
        if len(tail) == 0:
            rows.append({"ROI": roi, "emergence_idx": None})
            continue
            
        late_plateau = np.mean(tail)
        threshold = alpha * late_plateau
        emergence_idx = None
        
        if late_plateau > 0:
            for t in range(n_ckpt - min_consecutive + 1):
                window = d[t : t + min_consecutive]
                if not np.any(np.isnan(window)) and np.all(window >= threshold):
                    emergence_idx = t
                    break
        
        rows.append({
            "ROI": roi, 
            "late_plateau": late_plateau, 
            "threshold": threshold,
            "emergence_index": emergence_idx,
            "emergence_ckpt": checkpoint_list[emergence_idx] if emergence_idx is not None else None
        })
    return pd.DataFrame(rows)

def changepoint_test_deltaF(cluster_mean_scores, checkpoint_list, rois, min_size=3, n_perm=5000, seed=0, alpha_fdr=0.05):
    rng = np.random.default_rng(seed)
    delta = cluster_mean_scores[0] - cluster_mean_scores[1]
    rows = []

    def _fit_linear(y, x):
        X = np.column_stack([np.ones_like(x), x])
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        yhat = X @ beta
        sse = np.sum((y - yhat) ** 2)
        return sse, yhat

    for r_idx, roi in enumerate(rois):
        y_full = delta[r_idx, :]
        mask = ~np.isnan(y_full)
        if np.sum(mask) < 2 * min_size:
            rows.append({"ROI": roi, "p_raw": np.nan, "cp_index": None})
            continue

        y = y_full[mask]
        ckpts_used = [checkpoint_list[i] for i, ok in enumerate(mask) if ok]
        x = np.log10(np.array(ckpts_used, dtype=float))
        n = len(y)

        best_sse2 = np.inf
        best_cp = None
        
        # Calculate Observed SSE0
        sse0, yhat0 = _fit_linear(y, x)
        
        for cp in range(min_size, n - min_size + 1):
            sse1, _ = _fit_linear(y[:cp], x[:cp])
            sse2, _ = _fit_linear(y[cp:], x[cp:])
            if (sse1 + sse2) < best_sse2:
                best_sse2 = sse1 + sse2
                best_cp = cp
        
        improve_obs = sse0 - best_sse2
        resid = y - yhat0
        
        cnt_better = 0
        for _ in range(n_perm):
            yb = yhat0 + rng.permutation(resid)
            b_sse = np.inf
            for cp in range(min_size, n - min_size + 1):
                s1, _ = _fit_linear(yb[:cp], x[:cp])
                s2, _ = _fit_linear(yb[cp:], x[cp:])
                if (s1 + s2) < b_sse:
                    b_sse = s1 + s2
            if (sse0 - b_sse) >= improve_obs:
                cnt_better += 1
        
        rows.append({
            "ROI": roi, 
            "cp_ckpt": ckpts_used[best_cp] if best_cp is not None else None,
            "p_raw": (cnt_better + 1) / (n_perm + 1)
        })

    df = pd.DataFrame(rows)
    if HAS_STATSMODELS and not df["p_raw"].isna().all():
        valid_mask = ~df["p_raw"].isna()
        rej, p_corr, _, _ = multipletests(df.loc[valid_mask, "p_raw"], alpha=alpha_fdr, method="fdr_bh")
        df.loc[valid_mask, "p_fdr"] = p_corr
        df.loc[valid_mask, "signif_fdr"] = rej
        
    return df

def test_early_reversal(cluster_mean_scores, checkpoint_list, rois, early_cutoff=64):
    delta = cluster_mean_scores[0] - cluster_mean_scores[1]
    early_mask = np.array(checkpoint_list) <= early_cutoff
    last_k = 5
    rows = []
    
    for r_idx, roi in enumerate(rois):
        d_early = delta[r_idx, early_mask]
        d_early = d_early[~np.isnan(d_early)]
        d_late = delta[r_idx, -last_k:]
        d_late = d_late[~np.isnan(d_late)]
        
        t_early, p_early = ttest_1samp(d_early, 0, alternative='less') if len(d_early) > 1 else (np.nan, np.nan)
        t_late, p_late = ttest_1samp(d_late, 0, alternative='greater') if len(d_late) > 1 else (np.nan, np.nan)
            
        rows.append({
            "ROI": roi,
            "early_mean": np.mean(d_early) if len(d_early)>0 else np.nan,
            "p_early_less_0": p_early,
            "late_mean": np.mean(d_late) if len(d_late)>0 else np.nan,
            "p_late_greater_0": p_late
        })
    return pd.DataFrame(rows)

def compute_temporal_fluctuation(cluster_mean_scores, rois):
    delta = cluster_mean_scores[0] - cluster_mean_scores[1]
    rows = []
    for r_idx, roi in enumerate(rois):
        d = delta[r_idx, :]
        d = d[~np.isnan(d)]
        if len(d) > 1:
            rows.append({"ROI": roi, "delta_t_std": np.std(d)})
    return pd.DataFrame(rows)

def roi_module_interaction_on_score(cluster_mean_scores, checkpoint_list, rois, out_csv_path=None, alpha_fdr=0.05):
    rows = []
    for t_idx, ckpt in enumerate(checkpoint_list):
        for r_idx, roi in enumerate(rois):
            for m in [0, 1]:
                val = cluster_mean_scores[m][r_idx, t_idx]
                if not np.isnan(val):
                    rows.append({"Checkpoint": str(ckpt), "ROI": roi, "Module": str(m), "Score": val})
    
    overall = {"p_interaction": np.nan}
    if HAS_SM and rows:
        df = pd.DataFrame(rows)
        try:
            model = smf.ols("Score ~ ROI * Module + Checkpoint", data=df)
            res = model.fit(cov_type="cluster", cov_kwds={"groups": df["Checkpoint"]})
            terms = [p for p in res.params.index if ":Module" in p and "ROI" in p]
            if terms:
                overall["p_interaction"] = res.wald_test(terms).pvalue
        except Exception:
            pass
            
    overall_df = pd.DataFrame([overall])

    per_roi_rows = []
    for r_idx, roi in enumerate(rois):
        delta = cluster_mean_scores[0][r_idx] - cluster_mean_scores[1][r_idx]
        delta = delta[~np.isnan(delta)]
        if len(delta) > 1:
            t_stat, p = ttest_1samp(delta, 0)
            d = np.mean(delta) / np.std(delta, ddof=1)
            per_roi_rows.append({"ROI": roi, "delta_mean": np.mean(delta), "t": t_stat, "p_raw": p, "cohens_d": d})
    
    per_roi_df = pd.DataFrame(per_roi_rows)
    if HAS_STATSMODELS and not per_roi_df.empty:
        valid = ~per_roi_df["p_raw"].isna()
        _, per_roi_df.loc[valid, "p_fdr"], _, _ = multipletests(per_roi_df.loc[valid, "p_raw"], method="fdr_bh")

    if out_csv_path:
        overall_df.to_csv(out_csv_path.replace(".csv", "_overall.csv"), index=False)
        per_roi_df.to_csv(out_csv_path.replace(".csv", "_per_roi.csv"), index=False)

    return overall_df, per_roi_df

def analyze_geometry_fmri_within_cluster(fmri_all, all_entropy, all_curv, layer_cluster_labels, cluster_id, rois, average='checkpoint'):
    """
    Correlate average geometry with fMRI scores within a cluster.
    """
    C, L, R = fmri_all.shape
    
    # Layer selection
    if cluster_id == -1:
        layers_in_cluster = np.arange(L)
    elif cluster_id == -2:
        layers_in_cluster = np.array([l for l in range(L) if layer_cluster_labels[l] == 1 and l != 0])
    else:
        layers_in_cluster = np.where(layer_cluster_labels == cluster_id)[0]
    
    entropy_cluster = all_entropy[:, layers_in_cluster]
    curv_cluster = all_curv[:, layers_in_cluster]
    fmri_cluster = fmri_all[:, layers_in_cluster, :]

    if average == 'checkpoint':
        # Average over checkpoints -> (L,) points
        entropy_feat = np.nanmean(entropy_cluster, axis=0) # (L,)
        curv_feat = np.nanmean(curv_cluster, axis=0)
        fmri_feat = np.nanmean(fmri_cluster, axis=0) # (L, R)
    elif average == 'layer':
        # Average over layers -> (C,) points
        entropy_feat = np.nanmean(entropy_cluster, axis=1) # (C,)
        curv_feat = np.nanmean(curv_cluster, axis=1)
        fmri_feat = np.nanmean(fmri_cluster, axis=1) # (C, R)
    elif average == 'all':
        # No average -> (C*L,)
        entropy_feat = entropy_cluster.flatten()
        curv_feat = curv_cluster.flatten()
        fmri_feat = fmri_cluster.reshape(-1, R)
    else:
        raise ValueError("Invalid average mode")

    records = []
    for r_idx, roi in enumerate(rois):
        y = fmri_feat[:, r_idx]
        mask = ~np.isnan(y) & ~np.isnan(entropy_feat) & ~np.isnan(curv_feat)
        
        if mask.sum() > 2:
            r_ent, p_ent = pearsonr(entropy_feat[mask], y[mask])
            r_curv, p_curv = pearsonr(curv_feat[mask], y[mask])
            
            sl_e, int_e = np.polyfit(entropy_feat[mask], y[mask], 1)
            sl_c, int_c = np.polyfit(curv_feat[mask], y[mask], 1)
        else:
            r_ent, p_ent, r_curv, p_curv = [np.nan] * 4
            sl_e, int_e, sl_c, int_c = [np.nan] * 4

        records.append({
            "ROI": roi,
            "corr_entropy": r_ent, "p_entropy": p_ent,
            "corr_curvature": r_curv, "p_curvature": p_curv,
            "slope_entropy": sl_e, "intercept_entropy": int_e,
            "slope_curvature": sl_c, "intercept_curvature": int_c
        })
    
    stats_df = pd.DataFrame(records)
    if HAS_STATSMODELS:
        for col in ["p_entropy", "p_curvature"]:
            if not stats_df[col].isna().all():
                mask = ~stats_df[col].isna()
                _, p_corr, _, _ = multipletests(stats_df.loc[mask, col], alpha=0.05, method="fdr_bh")
                stats_df.loc[mask, f"{col}_fdr"] = p_corr

    return stats_df, entropy_feat, curv_feat, fmri_feat

# ========================================================
#  Robust Geometry-fMRI Analysis (Fig 3 Methods)
# ========================================================

def analyze_geometry_fmri_robust(fmri_all, all_entropy, all_curv, layer_cluster_labels, cluster_id, rois, checkpoint_list):
    """
    Perform robust analyses for geometry-brain alignment (Fig 3).
    Method A: Partial Correlation F ~ G + log(step) (Aggregated data)
    Method B: First Difference Correlation (Delta F vs Delta G)
    Method C: Within-Checkpoint Regression F' ~ G' (Standardized within checkpoint)
    """
    layers_idx = np.where(layer_cluster_labels == cluster_id)[0]
    
    # helper for robust zscore (handles NaN)
    def robust_zscore(arr):
        mu = np.nanmean(arr)
        sigma = np.nanstd(arr)
        return (arr - mu) / sigma if sigma > 0 else arr

    # --- Dataset for Method A & B (Aggregated, Global Standardization) ---
    ent_agg_raw = np.nanmean(all_entropy[:, layers_idx], axis=1) # (C,)
    curv_agg_raw = np.nanmean(all_curv[:, layers_idx], axis=1)   # (C,)
    fmri_agg_raw = np.nanmean(fmri_all[:, layers_idx, :], axis=1) # (C, R)
    
    ent_agg_z = robust_zscore(ent_agg_raw)
    curv_agg_z = robust_zscore(curv_agg_raw)
    fmri_agg_z = np.zeros_like(fmri_agg_raw)
    for r in range(len(rois)):
        fmri_agg_z[:, r] = robust_zscore(fmri_agg_raw[:, r])
        
    log_step = np.log(np.array(checkpoint_list, dtype=float)) 

    # --- Dataset for Method C (Layer-wise, Within-Checkpoint Standardization) ---
    # We construct a long-form DF but perform Z-scoring grouped by Checkpoint
    c_records = []
    
    # Pre-calculate within-checkpoint stats to standardize manually or use transform later
    # Actually simpler to build DF first then transform
    for c_i, ckpt in enumerate(checkpoint_list):
        for l_i, layer_abs in enumerate(layers_idx):
            e = all_entropy[c_i, layer_abs]
            v = all_curv[c_i, layer_abs]
            for r_i, roi in enumerate(rois):
                score = fmri_all[c_i, layer_abs, r_i]
                c_records.append({
                    "Checkpoint": str(ckpt), 
                    "Layer": str(layer_abs), 
                    "Entropy": e,
                    "Curvature": v,
                    "fMRI": score,
                    "ROI": roi
                })
    df_long = pd.DataFrame(c_records)
    
    # Perform Within-Checkpoint Z-Score per ROI
    # Group by Checkpoint AND ROI (since ROI scores differ)
    # Actually df_long has one row per (Ckpt, Layer, ROI).
    # We want to normalize across Layers for fixed (Ckpt, ROI).
    if not df_long.empty:
        df_long['Entropy_Z'] = df_long.groupby(['Checkpoint', 'ROI'])['Entropy'].transform(lambda x: (x - x.mean())/x.std())
        df_long['Curvature_Z'] = df_long.groupby(['Checkpoint', 'ROI'])['Curvature'].transform(lambda x: (x - x.mean())/x.std())
        df_long['fMRI_Z'] = df_long.groupby(['Checkpoint', 'ROI'])['fMRI'].transform(lambda x: (x - x.mean())/x.std())

    method_a_results = []
    method_b_results = []
    method_c_results = []

    for r_i, roi in enumerate(rois):
        # --- Method A (Partial Reg) ---
        y = fmri_agg_z[:, r_i]
        ent = ent_agg_z
        curv = curv_agg_z
        
        valid_a = ~np.isnan(y) & ~np.isnan(ent) & ~np.isnan(curv)
        beta_e, p_e, se_e, beta_c, p_c, se_c = [np.nan]*6
        if np.sum(valid_a) > 3 and HAS_SM:
            try:
                df_a = pd.DataFrame({"y": y[valid_a], "ent": ent[valid_a], "curv": curv[valid_a], "t": log_step[valid_a]})
                res_e = smf.ols("y ~ ent + t", data=df_a).fit()
                beta_e = res_e.params["ent"]
                p_e = res_e.pvalues["ent"]
                se_e = res_e.bse["ent"]
                
                res_c = smf.ols("y ~ curv + t", data=df_a).fit()
                beta_c = res_c.params["curv"]
                p_c = res_c.pvalues["curv"]
                se_c = res_c.bse["curv"]
            except:
                pass
        method_a_results.append({
            "ROI": roi,
            "Ent_Beta_LogT": beta_e, "Ent_p_LogT": p_e, "Ent_SE_LogT": se_e,
            "Curv_Beta_LogT": beta_c, "Curv_p_LogT": p_c, "Curv_SE_LogT": se_c
        })

        # --- Method B (First Difference) ---
        valid_b = valid_a 
        if np.sum(valid_b) > 2:
            dy = np.diff(y[valid_b])
            dent = np.diff(ent[valid_b])
            dcurv = np.diff(curv[valid_b])
            r_ent_diff, p_ent_diff = pearsonr(dy, dent)
            r_curv_diff, p_curv_diff = pearsonr(dy, dcurv)
            if len(dy) > 2:
                r_ent_lag, p_ent_lag = pearsonr(dy[1:], dent[:-1])
                r_curv_lag, p_curv_lag = pearsonr(dy[1:], dcurv[:-1])
            else:
                r_ent_lag, p_ent_lag, r_curv_lag, p_curv_lag = [np.nan]*4
        else:
            r_ent_diff, p_ent_diff, r_curv_diff, p_curv_diff = [np.nan]*4
            r_ent_lag, p_ent_lag, r_curv_lag, p_curv_lag = [np.nan]*4
            
        method_b_results.append({
            "ROI": roi,
            "Ent_Corr_Diff": r_ent_diff, "Ent_p_Diff": p_ent_diff,
            "Curv_Corr_Diff": r_curv_diff, "Curv_p_Diff": p_curv_diff,
            "Ent_Corr_LagDiff": r_ent_lag, "Ent_p_LagDiff": p_ent_lag, 
            "Curv_Corr_LagDiff": r_curv_lag, "Curv_p_LagDiff": p_curv_lag
        })

        # --- Method C (Within-Checkpoint Regression, Cluster-Robust SE) ---
        beta_fe_e, p_fe_e, se_fe_e, obs_e = [np.nan]*4
        beta_fe_c, p_fe_c, se_fe_c, obs_c = [np.nan]*4
        
        if HAS_SM and not df_long.empty:
            df_roi_full = df_long[df_long["ROI"] == roi]
            
            # 1. Entropy (Independent DropNA)
            df_e = df_roi_full.dropna(subset=["fMRI_Z", "Entropy_Z", "Checkpoint"])
            if len(df_e) > 5:
                try:
                    # Model: fMRI_Z ~ Entropy_Z
                    # Since data is centered per checkpoint, intercept should be near 0.
                    # We pool all checkpoints and cluster SE by Checkpoint.
                    res_fe_e = smf.ols("fMRI_Z ~ Entropy_Z", data=df_e).fit(
                        cov_type="cluster", cov_kwds={"groups": df_e["Checkpoint"]}
                    )
                    beta_fe_e = res_fe_e.params["Entropy_Z"]
                    p_fe_e = res_fe_e.pvalues["Entropy_Z"]
                    se_fe_e = res_fe_e.bse["Entropy_Z"]
                    obs_e = int(res_fe_e.nobs)
                except:
                    pass

            # 2. Curvature (Independent DropNA)
            df_c = df_roi_full.dropna(subset=["fMRI_Z", "Curvature_Z", "Checkpoint"])
            if len(df_c) > 5:
                try:
                    res_fe_c = smf.ols("fMRI_Z ~ Curvature_Z", data=df_c).fit(
                        cov_type="cluster", cov_kwds={"groups": df_c["Checkpoint"]}
                    )
                    beta_fe_c = res_fe_c.params["Curvature_Z"]
                    p_fe_c = res_fe_c.pvalues["Curvature_Z"]
                    se_fe_c = res_fe_c.bse["Curvature_Z"]
                    obs_c = int(res_fe_c.nobs)
                except:
                    pass

        method_c_results.append({
            "ROI": roi,
            "Ent_Beta_FE": beta_fe_e, "Ent_p_FE": p_fe_e, "Ent_SE_FE": se_fe_e, "Ent_N": obs_e,
            "Curv_Beta_FE": beta_fe_c, "Curv_p_FE": p_fe_c, "Curv_SE_FE": se_fe_c, "Curv_N": obs_c
        })

    return pd.DataFrame(method_a_results), pd.DataFrame(method_b_results), pd.DataFrame(method_c_results), df_long

def analyze_geometry_predicts_change(fmri_all, all_entropy, all_curv, layer_cluster_labels, cluster_id, rois):
    """
    Regress Delta F (change in fMRI) vs Geometry (G).
    Contemporaneous: dF(t) ~ G(t)
    Lagged: dF(t) ~ G(t-1)
    """
    layers_idx = np.where(layer_cluster_labels == cluster_id)[0]
    
    # Aggregate data
    ent_agg = np.nanmean(all_entropy[:, layers_idx], axis=1) # (C,)
    curv_agg = np.nanmean(all_curv[:, layers_idx], axis=1)   # (C,)
    fmri_agg = np.nanmean(fmri_all[:, layers_idx, :], axis=1) # (C, R)
    
    results = []
    
    for r_i, roi in enumerate(rois):
        y = fmri_agg[:, r_i]
        
        # Calculate Delta F (dyes)
        # dF[t] = F[t] - F[t-1]. Length C-1.
        dF = np.diff(y)
        
        # Contemporaneous Geometry G[t] (for t=1..end) -> G[1:]
        G_ent_curr = ent_agg[1:]
        G_curv_curr = curv_agg[1:]
        
        # Lagged Geometry G[t-1] (for t=1..end) -> G[:-1]
        G_ent_prev = ent_agg[:-1]
        G_curv_prev = curv_agg[:-1]
        
        # Masks for validity
        valid_curr = ~np.isnan(dF) & ~np.isnan(G_ent_curr) & ~np.isnan(G_curv_curr)
        valid_prev = ~np.isnan(dF) & ~np.isnan(G_ent_prev) & ~np.isnan(G_curv_prev)
        
        # Stats
        r_ent_curr, p_ent_curr, r_curv_curr, p_curv_curr = [np.nan]*4
        r_ent_prev, p_ent_prev, r_curv_prev, p_curv_prev = [np.nan]*4
        
        if np.sum(valid_curr) > 2:
            r_ent_curr, p_ent_curr = pearsonr(dF[valid_curr], G_ent_curr[valid_curr])
            r_curv_curr, p_curv_curr = pearsonr(dF[valid_curr], G_curv_curr[valid_curr])
            
        if np.sum(valid_prev) > 2:
            r_ent_prev, p_ent_prev = pearsonr(dF[valid_prev], G_ent_prev[valid_prev])
            r_curv_prev, p_curv_prev = pearsonr(dF[valid_prev], G_curv_prev[valid_prev])
            
        results.append({
            "ROI": roi,
            "Ent_Corr_dF_G(t)": r_ent_curr, "Ent_p_dF_G(t)": p_ent_curr,
            "Curv_Corr_dF_G(t)": r_curv_curr, "Curv_p_dF_G(t)": p_curv_curr,
            "Ent_Corr_dF_G(t-1)": r_ent_prev, "Ent_p_dF_G(t-1)": p_ent_prev,
            "Curv_Corr_dF_G(t-1)": r_curv_prev, "Curv_p_dF_G(t-1)": p_curv_prev
        })
        
    return pd.DataFrame(results)

def analyze_delta_geometry_predict_delta(fmri_all, all_entropy, all_curv, layer_cluster_labels, checkpoint_list, rois):
    """
    Q2: Does Geometry Explain Module Advantage Delta F(t)?
    
    Models:
    1. Delta F ~ Delta G + log(step)
       - Target: Does geometric difference drive functional difference?
       - Metric: Beta_DeltaG, Delta R2 (vs baseline Delta F ~ log(step))
    
    2. Delta F ~ G_c0 + G_c1 + log(step)
       - Target: Which cluster's geometry drives the difference more?
    
    3. Layer Advantage (Method C style)
       - For layers l in Cluster 0:
       - (F_l(t) - Mean_F_c1(t)) ~ G_l(t) + Checkpoint_Fixed_Effects
    """
    if not HAS_SM:
        print("[WARNING] Statsmodels not installed. Skipping analyze_delta_geometry_predict_delta.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    c0_idx = np.where(layer_cluster_labels == 0)[0]
    c1_idx = np.where(layer_cluster_labels == 1)[0]
    
    # Aggregates (Time, ROI) or (Time,)
    # fmri: (C, L, R) -> (C, R)
    F_c0 = np.nanmean(fmri_all[:, c0_idx, :], axis=1)
    F_c1 = np.nanmean(fmri_all[:, c1_idx, :], axis=1)
    Delta_F = F_c0 - F_c1 # (C, R)
    
    # Geometry: (C, L) -> (C,)
    E_c0 = np.nanmean(all_entropy[:, c0_idx], axis=1)
    E_c1 = np.nanmean(all_entropy[:, c1_idx], axis=1)
    Delta_E = E_c0 - E_c1
    
    C_c0 = np.nanmean(all_curv[:, c0_idx], axis=1)
    C_c1 = np.nanmean(all_curv[:, c1_idx], axis=1)
    Delta_C = C_c0 - C_c1
    
    log_step = np.log(np.array(checkpoint_list, dtype=float))
    
    # --- Results Containers ---
    res_delta_delta = []
    res_split_reg = []
    
    for r_i, roi in enumerate(rois):
        y = Delta_F[:, r_i]
        valid = ~np.isnan(y) & ~np.isnan(Delta_E) & ~np.isnan(Delta_C)
        
        if valid.sum() > 5:
            df_reg = pd.DataFrame({
                "dF": y[valid],
                "dE": Delta_E[valid],
                "dC": Delta_C[valid],
                "Ec0": E_c0[valid], "Ec1": E_c1[valid],
                "Cc0": C_c0[valid], "Cc1": C_c1[valid],
                "log_t": log_step[valid]
            })
            
            # --- Model 1: Delta F ~ Delta G + log(step) ---
            # Baseline
            base_mod = smf.ols("dF ~ log_t", data=df_reg).fit()
            base_r2 = base_mod.rsquared
            
            # Entropy
            mod_e = smf.ols("dF ~ dE + log_t", data=df_reg).fit()
            res_delta_delta.append({
                "ROI": roi, "Feature": "Entropy",
                "Beta_dG": mod_e.params["dE"], "P_dG": mod_e.pvalues["dE"],
                "R2": mod_e.rsquared, "Delta_R2": mod_e.rsquared - base_r2
            })
            
            # Curvature
            mod_c = smf.ols("dF ~ dC + log_t", data=df_reg).fit()
            res_delta_delta.append({
                "ROI": roi, "Feature": "Curvature",
                "Beta_dG": mod_c.params["dC"], "P_dG": mod_c.pvalues["dC"],
                "R2": mod_c.rsquared, "Delta_R2": mod_c.rsquared - base_r2
            })
            
            # --- Model 2: Delta F ~ G_c0 + G_c1 + log(step) ---
            # Entropy
            mod_e2 = smf.ols("dF ~ Ec0 + Ec1 + log_t", data=df_reg).fit()
            res_split_reg.append({
                "ROI": roi, "Feature": "Entropy",
                "Beta_Gc0": mod_e2.params["Ec0"], "P_Gc0": mod_e2.pvalues["Ec0"],
                "Beta_Gc1": mod_e2.params["Ec1"], "P_Gc1": mod_e2.pvalues["Ec1"],
                "R2": mod_e2.rsquared
            })
            
            # Curvature
            mod_c2 = smf.ols("dF ~ Cc0 + Cc1 + log_t", data=df_reg).fit()
            res_split_reg.append({
                "ROI": roi, "Feature": "Curvature",
                "Beta_Gc0": mod_c2.params["Cc0"], "P_Gc0": mod_c2.pvalues["Cc0"],
                "Beta_Gc1": mod_c2.params["Cc1"], "P_Gc1": mod_c2.pvalues["Cc1"],
                "R2": mod_c2.rsquared
            })
            
        else:
            # Append NaNs if not enough data
            for feat in ["Entropy", "Curvature"]:
                res_delta_delta.append({"ROI": roi, "Feature": feat, "Beta_dG": np.nan, "P_dG": np.nan, "R2": np.nan, "Delta_R2": np.nan})
                res_split_reg.append({"ROI": roi, "Feature": feat, "Beta_Gc0": np.nan, "P_Gc0": np.nan, "Beta_Gc1": np.nan, "P_Gc1": np.nan, "R2": np.nan})

    # --- Model 3: Layer Advantage (Method C style) --- 
    # F_l(t) - Mean_F_c1(t) ~ G_l(t) + Checkpoint_FE
    # Only for layers in C0
    
    # Pre-calculate Mean_F_c1(t) --> shape (C, R)
    # Already computed as F_c1
    
    layer_adv_rows = []
    
    # Iterate over layers in C0
    for l_idx in c0_idx:
        # Get Geometry for this layer: shape (C,)
        e_l = all_entropy[:, l_idx]
        c_l = all_curv[:, l_idx]
        
        for r_i, roi in enumerate(rois):
            # Get fMRI for this layer: shape (C,)
            f_l = fmri_all[:, l_idx, r_i]
            # Get baseline fMRI (Cluster 1 mean): shape (C,)
            f_base = F_c1[:, r_i]
            
            # Layer Advantage
            f_adv = f_l - f_base
            
            for ckpt_i, ckpt in enumerate(checkpoint_list):
                if not (np.isnan(f_adv[ckpt_i]) or np.isnan(e_l[ckpt_i]) or np.isnan(c_l[ckpt_i])):
                    layer_adv_rows.append({
                        "ROI": roi,
                        "Checkpoint": str(ckpt),
                        "LayerAdvantage": f_adv[ckpt_i],
                        "Entropy": e_l[ckpt_i],
                        "Curvature": c_l[ckpt_i]
                    })
    
    df_layer = pd.DataFrame(layer_adv_rows)
    res_layer_adv = []
    
    if not df_layer.empty:
        for roi in rois:
            df_sub = df_layer[df_layer["ROI"] == roi]
            if len(df_sub) > 10:
                try:
                    # Entropy
                    mod_e_fe = smf.ols("LayerAdvantage ~ Entropy + C(Checkpoint)", data=df_sub).fit()
                    # Curvature
                    mod_c_fe = smf.ols("LayerAdvantage ~ Curvature + C(Checkpoint)", data=df_sub).fit()
                    
                    res_layer_adv.append({
                        "ROI": roi,
                        "Beta_Ent": mod_e_fe.params["Entropy"], "P_Ent": mod_e_fe.pvalues["Entropy"],
                        "Beta_Curv": mod_c_fe.params["Curvature"], "P_Curv": mod_c_fe.pvalues["Curvature"]
                    })
                except Exception as e:
                    # print(f"Error in FE model for {roi}: {e}")
                    pass
            else:
                 res_layer_adv.append({
                    "ROI": roi, 
                    "Beta_Ent": np.nan, "P_Ent": np.nan, 
                    "Beta_Curv": np.nan, "P_Curv": np.nan
                })

    # Prepare a long dataframe for plotting residuals (concat of df_reg)
    # We re-construct it but covering all ROIs in a unified way if needed, 
    # but since df_reg is per ROI, we might just want to return a function or dict of dataframes.
    # For simplicity, we won't return the massive DF here unless requested. 
    # Instead, we'll return a dictionary of {ROI: df_reg} for the top ROIs to plotting.
    # Actually, let's just make a helper for plotting that re-calculates locally when needed.
    
    return pd.DataFrame(res_delta_delta), pd.DataFrame(res_split_reg), pd.DataFrame(res_layer_adv)

# ========================================================
#  Plotting fMRI
# ========================================================

def plot_fmri_cluster_timecourses(cluster_mean_scores, checkpoint_list, rois, model):
    C = len(checkpoint_list)
    R = len(rois)
    n_cols = 3
    n_rows = int(np.ceil(R / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
    axes = axes.flatten()

    for r_idx, roi in enumerate(rois):
        ax = axes[r_idx]
        for clu, color in zip([0, 1], ["blue", "red"]):
            y = cluster_mean_scores[clu][r_idx, :]
            ax.plot(range(C), y, color=color, marker='o', label="High" if clu==1 else "Low")
        
        ax.set_xticks(range(C))
        ax.set_xticklabels(checkpoint_list, rotation=45, fontsize=8)
        ax.set_title(shorten_roi_label(roi),fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(get_cluster_outpath(model, "fmri_cluster_timecourses_all_rois.png"))
    plt.close()

def plot_fmri_cluster_timecourses_diff(cluster_mean_scores, cluster_std_scores, checkpoint_list, rois, model):
    C = len(checkpoint_list)
    R = len(rois)
    n_cols = 3
    n_rows = int(np.ceil(R / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
    axes = axes.flatten()

    for r_idx, roi in enumerate(rois):
        ax = axes[r_idx]
        diff = cluster_mean_scores[0][r_idx, :] - cluster_mean_scores[1][r_idx, :]
        err = np.sqrt(cluster_std_scores[0][r_idx, :]**2 + cluster_std_scores[1][r_idx, :]**2)
        
        ax.plot(range(C), diff, color="blue", label = 'Low - High')
        ax.fill_between(range(C), diff-err, diff+err, color="blue", alpha=0.2, label = "±1 SE")
        ax.axhline(0, color="black", linestyle="--", label = "Zero Line")
        
        ax.set_xticks(range(C))
        ax.set_xticklabels(checkpoint_list, rotation=45, fontsize=8)
        ax.set_title(shorten_roi_label(roi),fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(get_cluster_outpath(model, "fmri_cluster_timecourse_diff_all_rois.png"))
    plt.close()

def plot_fig5_heatmap(fmri_all, layer_cluster_labels, checkpoint_list, rois, model):
    C, L, R = fmri_all.shape
    sorted_layers = np.concatenate([np.where(layer_cluster_labels == 0)[0], np.where(layer_cluster_labels == 1)[0]])
    boundary = len(np.where(layer_cluster_labels == 0)[0]) - 0.5
    
    for r_idx, roi in enumerate(rois):
        heat = fmri_all[:, sorted_layers, r_idx].T
        plt.figure(figsize=(10, 6))
        sns.heatmap(heat, cmap="viridis", xticklabels=checkpoint_list, yticklabels=sorted_layers)
        plt.axhline(boundary, color="red", linestyle="--")
        plt.title(f"ROI: {roi}")
        plt.tight_layout()
        plt.savefig(get_cluster_outpath(model, f"fig5_heatmap_{roi}.png"))
        plt.close()

def plot_geometry_fmri_scatter(entropy_feat, curv_feat, fmri_feat, rois, cluster_id, stats_df, model):
    # Backward compatible plotter for Method A (basic scatter)
    R = len(rois)
    n_cols = 3
    n_rows = int(np.ceil(R / n_cols))
    
    for feat_name, feat_data in [("Entropy", entropy_feat), ("Curvature", curv_feat)]:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten()
        
        for r_idx, roi in enumerate(rois):
            ax = axes[r_idx]
            y = fmri_feat[:, r_idx]
            
            mask = ~np.isnan(feat_data) & ~np.isnan(y)
            if mask.sum() > 0:
                ax.scatter(feat_data[mask], y[mask], alpha=0.6)
                # Plot line handled separately in full pipeline
            ax.set_title(roi)
            ax.set_xlabel(feat_name)
            ax.set_ylabel("fMRI Score")
            
        plt.tight_layout()
        plt.savefig(get_cluster_outpath(model, f"cluster{cluster_id}_{feat_name}_vs_fmri.png"))
        plt.close()

def plot_snapshot_scatter_zscored(df_long, roi, feat, model):
    """
    Fig 3a: Curvature_z vs fMRI_z (Snapshot)
    """
    if df_long.empty: return
    
    df_sub = df_long[df_long["ROI"] == roi].dropna(subset=[f"{feat}_Z", "fMRI_Z"])
    
    plt.figure(figsize=(6, 5))
    sns.regplot(data=df_sub, x=f"{feat}_Z", y="fMRI_Z", 
                scatter_kws={'alpha':0.3, 's':15}, 
                line_kws={'color': 'red'})
    
    plt.xlabel(f"{feat} (Z-scored within ckpt)")
    plt.ylabel("fMRI Encoding (Z-scored within ckpt)")
    plt.title(f"Snapshot Coupling: {feat} vs fMRI\nROI: {roi}")
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(get_cluster_outpath(model, f"fig3a_snapshot_{feat}_{roi}.png"))
    plt.close()

def plot_forest_coefficients(df_stats, x_col, err_col, rois_to_plot, output_name, model, title=""):
    """
    Fig 3b/3c-right: Forest plot of coefficients
    """
    df_plot = df_stats[df_stats["ROI"].isin(rois_to_plot)].copy()
    if df_plot.empty: return

    # Sort by coefficient magnitude or ROI order? 
    # Let's keep original order or typical language network order if possible.
    # For now, sort by coefficient for readability
    df_plot = df_plot.sort_values(by=x_col, ascending=True)

    plt.figure(figsize=(6, max(4, len(df_plot)*0.3)))
    
    y_pos = np.arange(len(df_plot))
    plt.errorbar(df_plot[x_col], y_pos, xerr=1.96*df_plot[err_col], 
                 fmt='o', color='black', ecolor='gray', capsize=3)
    
    plt.axvline(0, color='red', linestyle='--')
    plt.yticks(y_pos, df_plot["ROI"])
    plt.xlabel("Coefficient (Beta)")
    plt.title(title)
    plt.grid(True, axis='x', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(get_cluster_outpath(model, output_name))
    plt.close()

def plot_trend_dual_axis(checkpoint_list, geom_series, fmri_series, geom_name, roi_name, model):
    """
    Fig 3c-left: Dual axis trend
    """
    x = np.array(checkpoint_list)
    
    fig, ax1 = plt.subplots(figsize=(7, 5))
    
    color = 'tab:red'
    ax1.set_xlabel('Checkpoint (Log Scale)')
    ax1.set_ylabel(f'{geom_name} (Cluster 0 Mean)', color=color)
    ax1.plot(x, geom_series, color=color, marker='o', label=geom_name)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_xscale('log')
    
    ax2 = ax1.twinx()  
    color = 'tab:blue'
    ax2.set_ylabel(f'fMRI Score ({roi_name})', color=color)  
    ax2.plot(x, fmri_series, color=color, marker='s', label='fMRI')
    ax2.tick_params(axis='y', labelcolor=color)
    
    plt.title(f"Joint Evolution: {geom_name} vs fMRI ({roi_name})")
    plt.tight_layout()
    plt.savefig(get_cluster_outpath(model, f"fig3c_trend_{geom_name}_{roi_name}.png"))
    plt.close()

def plot_partial_residual_scatter(df, x_col, y_col, covar_col, roi, feat, model):
    """
    Fig 3d: Residual(y|cov) vs Residual(x|cov)
    """
    valid = df.dropna(subset=[x_col, y_col, covar_col])
    if len(valid) < 5: return

    try:
        # Regress Y on Covar
        res_y = smf.ols(f"{y_col} ~ {covar_col}", data=valid).fit().resid
        # Regress X on Covar
        res_x = smf.ols(f"{x_col} ~ {covar_col}", data=valid).fit().resid
        
        plt.figure(figsize=(6, 5))
        sns.regplot(x=res_x, y=res_y, 
                    scatter_kws={'alpha':0.6}, 
                    line_kws={'color': 'red'})
        
        plt.xlabel(f"{feat} Gap (Residuals | log t)")
        plt.ylabel("Module Advantage F (Residuals | log t)")
        plt.title(f"Module Gap Coupling: {feat} vs fMRI\nROI: {roi}")
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()
        plt.savefig(get_cluster_outpath(model, f"fig3d_gap_residual_{feat}_{roi}.png"))
        plt.close()

    except Exception as e:
        print(f"Error plotting residuals: {e}")

def quantify_layer_heterogeneity(all_entropy, all_curv, checkpoint_list, early_threshold=1000, late_threshold=2000):
    """
    STAT-i: Quantify if layer heterogeneity (variance/IQR) increases from early to late training.
    Early: <= early_threshold
    Late: >= late_threshold
    """
    from scipy.stats import iqr

    n_ckpts = len(checkpoint_list)
    ckpts_arr = np.array(checkpoint_list)
    results = {}

    for name, data in [("Entropy", all_entropy), ("Curvature", all_curv)]:
        # data: (C, L)
        # Compute heterogeneity per checkpoint: IQR across layers
        # hetero[t] = IQR(data[t, :])
        hetero_trace = []
        for t in range(n_ckpts):
            vals = data[t, :]
            vals = vals[~np.isnan(vals)]
            hetero_trace.append(iqr(vals) if len(vals) > 1 else np.nan)
        
        hetero_trace = np.array(hetero_trace)
        
        # Compare Early vs Late based on step thresholds
        early_mask = ckpts_arr <= early_threshold
        late_mask = ckpts_arr >= late_threshold
        
        early_vals = hetero_trace[early_mask]
        late_vals = hetero_trace[late_mask]
        
        early_vals = early_vals[~np.isnan(early_vals)]
        late_vals = late_vals[~np.isnan(late_vals)]
        
        if len(early_vals) > 0 and len(late_vals) > 0:
            mean_early = np.mean(early_vals)
            mean_late = np.mean(late_vals)
            
            # Simple Permutation test: Late > Early?
            # Metric: Mean(Late) - Mean(Early)
            obs_diff = mean_late - mean_early
            pooled = np.concatenate([early_vals, late_vals])
            n_e = len(early_vals)
            n_l = len(late_vals)
            
            n_perm = 1000
            count = 0
            rng = np.random.default_rng(42)
            for _ in range(n_perm):
                perm = rng.permutation(pooled)
                p_l = np.mean(perm[:n_l])
                p_e = np.mean(perm[n_l:])
                if (p_l - p_e) >= obs_diff:
                    count += 1
            p_val = (count + 1) / (n_perm + 1)
            
            results[name] = {
                "mean_early": mean_early,
                "mean_late": mean_late,
                "diff": obs_diff,
                "p_val": p_val
            }
        else:
            results[name] = None
            
    return results

def quantify_cluster_difference(all_entropy, all_curv, layer_cluster_labels, checkpoint_list):
    """
    STAT-ii-a: Quantify difference between Cluster 0 and Cluster 1.
    Calc effect size (Cohen's d) averaged over late checkpoints? 
    Or per checkpoint.
    User asks for "Cluster 0 systematically lower than Cluster 1".
    We can test this on pooled data of all checkpoints or just report typical Effect Size.
    Let's compute Cohen's d at each checkpoint and average it.
    """
    n_ckpts = len(checkpoint_list)
    out = {}
    
    c0 = np.where(layer_cluster_labels == 0)[0]
    c1 = np.where(layer_cluster_labels == 1)[0]

    for name, data in [("Entropy", all_entropy), ("Curvature", all_curv)]:
        ds = []
        ps = []
        for t in range(n_ckpts):
            vals_0 = data[t, c0]
            vals_1 = data[t, c1]
            
            vals_0 = vals_0[~np.isnan(vals_0)]
            vals_1 = vals_1[~np.isnan(vals_1)]
            
            if len(vals_0) > 1 and len(vals_1) > 1:
                # Cohen's d
                m0, m1 = np.mean(vals_0), np.mean(vals_1)
                s0, s1 = np.std(vals_0, ddof=1), np.std(vals_1, ddof=1)
                n0, n1 = len(vals_0), len(vals_1)
                
                s_pooled = np.sqrt(((n0-1)*s0**2 + (n1-1)*s1**2) / (n0+n1-2))
                d = (m1 - m0) / s_pooled # Positive if C1 > C0
                ds.append(d)
                
                # U-test
                _, p = mannwhitneyu(vals_1, vals_0, alternative='greater') # Test C1 > C0
                ps.append(p)
            else:
                ds.append(np.nan)
                ps.append(np.nan)
        
        # Report average d and proportion of significant checkpoints
        ds = np.array(ds)
        ps = np.array(ps)

        # FDR Correction across checkpoints
        mask = ~np.isnan(ps)
        ps_corr = np.full_like(ps, np.nan)
        if mask.any() and HAS_STATSMODELS:
            _, ps_corr[mask], _, _ = multipletests(ps[mask], alpha=0.05, method="fdr_bh")
        else:
            ps_corr[mask] = ps[mask]  # Fallback

        mean_d = np.nanmean(ds)
        # Check fraction of checkpoints where p_corr < 0.05
        frac_sig = np.nanmean(ps_corr < 0.05)
        
        out[name] = {"mean_cohen_d": mean_d, "frac_sig": frac_sig}

    return out

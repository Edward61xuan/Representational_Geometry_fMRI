"""
Clean & modular fit_mapping.py without ArgumentLogger.
This code loads fMRI + ANN only once, then loops over layers to compute layer-wise fmri-fit + geometry.

Features:
- No ArgumentLogger dependency.
- Load fMRI + ANN only once.
- Loop over layers for fmri-fit & geometry.
- Save per-layer fmri-fit results exactly like original code.
- Save entropy/curvature arrays once per model.
- Simple, clean, functional.
"""

import os, sys, json, argparse, pickle
from datetime import datetime
import torch
import math
import pandas as pd
from os.path import join

# Tuckute2024 framework classes
from BrainClasses import (
    BrainEncoder,
    ANNEncoder,
    Mapping,
    Metric,
    Preprocessor,
    Analysis,
    str2bool,
    str2none,
    format_source_layer,
)

# Project paths (your originals)
from src.paths import RESULTROOT, WEIGHTROOT, DATAROOT, ACTVROOT, LOGROOT, ANALYSISROOT


# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
date = datetime.now().strftime('%Y%m%d_%H%M%S')


# ===================================================================
# Helper functions
# ===================================================================

def ensure_dirs():
    """Create output directories if not exist."""
    for d in [RESULTROOT, WEIGHTROOT, ACTVROOT, ANALYSISROOT, LOGROOT]:
        os.makedirs(d, exist_ok=True)


def simple_store(data, path):
    """Save python object to pickle."""
    with open(path, "wb") as f:
        pickle.dump(data, f)


def load_fmri_data(args):
    """
    Load neural (fMRI) data + stimset from Tuckute2024 dataset.
    Returns: stimset, neural_data
    """
    df_data = pd.read_csv(f"{DATAROOT}/{args.target_dataset_fname}")

    # multi-subject average
    if '-' in args.UID:
        UIDs = [int(u) for u in args.UID.split('-')]
        df_data_UID = df_data.query("target_UID in @UIDs").groupby(["item_id", "roi"]).mean().reset_index()
    else:
        UID = int(args.UID)
        df_data_UID = df_data.query("target_UID == @UID")

    # pivot item × ROI
    neural_data = df_data_UID.pivot(index="item_id", columns="roi", values="response_target")
    neural_data.index = args.stimsetid + '.' + neural_data.index.astype(str)

    # stimset
    stimset = (
        df_data
        .query("item_id in @df_data_UID.item_id")
        .groupby("item_id")
        .first()
        .reset_index()[["item_id", "sentence"]]
    )
    stimset.index = args.stimsetid + '.' + stimset["item_id"].astype(str)

    return stimset, neural_data


def load_ann_activations(args, stimset):
    """Load ANN model and encode stimset ONCE."""
    ann = ANNEncoder(
        source_model=args.source_model,
        sent_embed=args.sent_embed,
        checkpoint=args.checkpoint,
        actv_cache_setting=args.actv_cache_setting,
        actv_cache_path=ACTVROOT
    )

    ann.encode(
        stimset=stimset,
        cache_new_actv=True,
        include_special_tokens=False,
        verbose=False
    )
    return ann


def ensure_perplexity(ann, stimset, stim_col='sentence'):
    """If `ann.perplexity` is missing or zero (e.g. activations loaded from cache),
    compute perplexity by running the model over the stimset and set `ann.perplexity`.
    This avoids editing BrainClasses while ensuring a proper PPL is available.
    """
    try:
        ppl_val = getattr(ann, 'perplexity', None)
    except Exception:
        ppl_val = None

    if ppl_val and float(ppl_val) > 0:
        return float(ppl_val)

    # Compute perplexity from model logits/loss if possible
    if not hasattr(ann, 'model') or not hasattr(ann, 'tokenizer'):
        return 0.0

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ann.model.to(device)
    ann.model.eval()

    total_loss = 0.0
    total_tokens = 0

    # stimset is a DataFrame with a 'sentence' column
    sentences = stimset[stim_col].astype(str).values
    with torch.no_grad():
        for sent in sentences:
            inputs = ann.tokenizer(sent, return_tensors='pt', truncation=True).to(device)
            # Some models compute loss only if labels are provided
            if 'labels' in ann.model.forward.__code__.co_varnames:
                outputs = ann.model(input_ids=inputs.input_ids, labels=inputs.input_ids)
            else:
                # Try to compute logits and cross-entropy manually if needed
                outputs = ann.model(input_ids=inputs.input_ids, return_dict=True)
                # If no loss, skip this sentence (conservative)
                if not hasattr(outputs, 'loss'):
                    continue
            loss = getattr(outputs, 'loss', None)
            if loss is None:
                continue
            seq_len = inputs.input_ids.size(1)
            total_loss += loss.item() * seq_len
            total_tokens += seq_len

    if total_tokens == 0:
        ann.perplexity = 0.0
    else:
        avg_loss = total_loss / total_tokens
        ann.avg_loss = avg_loss
        try:
            ann.perplexity = float(torch.exp(torch.tensor(avg_loss)).item())
        except Exception:
            ann.perplexity = float(math.exp(avg_loss))

    return float(ann.perplexity)


def compute_geometry(analysis, args):
    """Compute entropy + curvature for a layer."""
    entropy = analysis.entropy(dataset_level=True) if args.cal_entropy else None
    curvature = analysis.curvature(dataset_level=True) if args.cal_curvature else None
    return float(entropy), float(curvature)


def run_fmri_fit_layer(mapping, layer_id, args):
    """
    Perform full fmri fit (and CV) for one layer.
    All files saved exactly as in original logic.
    """

    # --- FULL FIT ---
    df_full_scores, d_weights, d_full_pred = mapping.fit_full_mapping()

    weight_root = WEIGHTROOT + f"/{args.source_model}_ckpt{args.checkpoint}_sentembed-{args.sent_embed}"
    result_root = RESULTROOT + f"/{args.source_model}_ckpt{args.checkpoint}_sentembed-{args.sent_embed}"
    os.makedirs(weight_root, exist_ok=True)
    os.makedirs(result_root, exist_ok=True)

    # Store identical behavior
    simple_store(d_weights, join(weight_root, f"mapping-full_layer={layer_id}.pkl"))
    simple_store(d_full_pred, join(result_root,  f"pred-full_layer={layer_id}.pkl"))

    # --- CV FIT ---
    if args.run_cv:
        df_cv_scores, df_cv_scores_folds, d_cv_pred = mapping.CV_score(
            k=args.k,
            store_pred_per_fold=False,
            permute_X=None,
            plot=None
        )
        df_cv_scores = pd.concat([df_cv_scores, df_full_scores], axis=1)
        simple_store(df_cv_scores, join(result_root, f"CV-k-{args.k}_layer={layer_id}.pkl"))

    return df_full_scores


# ===================================================================
# Main RUN logic
# ===================================================================

def run(args):
    """
    Single checkpoint → run all layers.
    """

    ensure_dirs()

    # simple logfile
    log_path = join(LOGROOT, f"fitmapping_model={args.source_model}_ckpt={args.checkpoint}_{date}.log")
    # Tee stdout/stderr to both console and log file
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    log_fh = open(log_path, "a+")

    class Tee:
        def __init__(self, *files):
            self.files = files

        def write(self, data):
            for f in self.files:
                try:
                    f.write(data)
                except Exception:
                    pass

        def flush(self):
            for f in self.files:
                try:
                    f.flush()
                except Exception:
                    pass

        def isatty(self):
            # Report true if any underlying stream is a tty
            for f in self.files:
                if hasattr(f, 'isatty') and f.isatty():
                    return True
            return False

    sys.stdout = Tee(original_stdout, log_fh)
    sys.stderr = Tee(original_stderr, log_fh)

    print("\n======== RUN START ========")
    print("Timestamp:", date)
    print(json.dumps(vars(args), indent=2))
    print("============================\n")

    # =============================
    # Load fMRI data (once)
    # =============================
    stimset, neural_data = load_fmri_data(args)

    # brain encoder
    brain = BrainEncoder()
    brain.encode(stimset=stimset, neural_data=neural_data, specific_target=None)

    # =============================
    # Load ANN model (once)
    # =============================
    ann = load_ann_activations(args, stimset)

    # Ensure perplexity is set even when activations were loaded from cache
    ppl_val = ensure_perplexity(ann, stimset, stim_col='sentence')
    print(f"[INFO] Model perplexity (loaded/computed): {ppl_val}")

    # common metric/preprocessor
    metric = Metric(metric=args.metric)
    preprocessor = Preprocessor(preprocess=args.preprocessor)

    # =============================
    # Loop through layers
    # =============================
    entropy_list = []
    curvature_list = []

    print("\n========== RUNNING ALL LAYERS ==========\n")

    for layer_id in range(args.num_layers):
        print(f"\n----- Layer {layer_id} -----")

        ann_layer = format_source_layer(args.source_model, layer_id)

        analysis = Analysis(
            ANNEncoder=ann,
            ann_layer=ann_layer,
            BrainEncoder=brain,
            mapping_class=args.mapping_class,
            metric=metric,
            Preprocessor=preprocessor,
            preprocess_X=args.preprocess_X,
            preprocess_y=args.preprocess_y
        )

        # geometry metrics
        entropy, curvature = compute_geometry(analysis, args)
        entropy_list.append(entropy)
        curvature_list.append(curvature)

        # fmri fit
        mapping = Mapping(
            ANNEncoder=ann,
            ann_layer=ann_layer,
            BrainEncoder=brain,
            mapping_class=args.mapping_class,
            metric=metric,
            Preprocessor=preprocessor,
            preprocess_X=args.preprocess_X,
            preprocess_y=args.preprocess_y
        )

        _df_full = run_fmri_fit_layer(mapping, layer_id, args)

    # =============================
    # Save full geometry arrays
    # =============================
    geometry_path = join(
        ANALYSISROOT,
        f"geometry_model={args.source_model}_ckpt={args.checkpoint}.pkl"
    )
    simple_store(
        {"entropy": entropy_list, "curvature": curvature_list},
        geometry_path
    )
    print("[INFO] Saved geometry arrays →", geometry_path)

    # =============================
    # Print model PPL
    # =============================
    print(f"\n[INFO] Model perplexity: {ann.perplexity}")
    print("======== RUN END ========\n")

    # return summary
    return {
        "ppl": ann.perplexity,
        "entropy": entropy_list,
        "curvature": curvature_list
    }


# ===================================================================
# Argparse config
# ===================================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--source_model", type=str, default="pythia-1b")
    parser.add_argument("--checkpoint", type=int, default=1)
    parser.add_argument("--num_layers", type=int, default=7)

    parser.add_argument("--sent_embed", type=str, default="last-tok")
    parser.add_argument("--actv_cache_setting", type=str, default="auto")

    parser.add_argument("--target_dataset_fname", type=str,
                        default="brain-lang-data_participant_20230728.csv")
    parser.add_argument("--UID", type=str, default="848-853-865-875-876")
    parser.add_argument("--stimsetid", type=str, default="beta-control-neural-T")

    parser.add_argument("--mapping_class", type=str, default="ridgeCV")
    parser.add_argument("--metric", type=str, default="pearsonr")
    parser.add_argument("--preprocessor", type=str2none, default=None)
    parser.add_argument("--preprocess_X", type=str2bool, default=False)
    parser.add_argument("--preprocess_y", type=str2bool, default=False)

    parser.add_argument("--cal_entropy", type=str2bool, default=True)
    parser.add_argument("--cal_curvature", type=str2bool, default=True)

    parser.add_argument("--run_cv", type=str2bool, default=True)
    parser.add_argument("--k", type=int, default=5)

    return parser.parse_args()


def main():
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()

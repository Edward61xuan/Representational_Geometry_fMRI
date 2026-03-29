"""
Configuration file for cluster analysis pipeline
"""
import os

# ========== Model Configuration ==========
MODEL = "pythia-1b"
LAYERS = 17
DATASET_LEVEL = True

# ========== Checkpoint Configuration ==========
CHECKPOINT_LIST = [
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
    1000, 2000, 4000, 8000,
    16000, 32000, 64000, 128000, 143000,
]

# ========== ROI Configuration ==========
ROIs = [
    "lang_LH_AntTemp",
    "lang_LH_IFG",
    "lang_LH_IFGorb",
    "lang_LH_MFG",
    "lang_LH_PostTemp",
    "lang_LH_netw",
]

# ========== Directory Configuration ==========
BASE_DIR = "/home/gpt/lyx/drive_suppress_brains/analysis"
FMRI_BASE_DIR = "/home/gpt/lyx/drive_suppress_brains/results"

# ========== Analysis Parameters ==========
# Clustering
KMEANS_N_CLUSTERS = 2
KMEANS_RANDOM_STATE = 42

# Bootstrap
BOOTSTRAP_N_BOOT = 200
BOOTSTRAP_SEED = 42

# Permutation test
PERMUTATION_N_PERM = 5000
PERMUTATION_SEED = 0
PERMUTATION_MIN_SIZE = 3

# Emergence step
EMERGENCE_LATE_K = 5
EMERGENCE_ALPHA = 1 / (2 ** 0.5)  # 1/sqrt(2)
EMERGENCE_MIN_CONSECUTIVE = 2

# FDR correction
FDR_ALPHA = 0.05

# ========== File Templates ==========
GEOMETRY_TEMPLATE = "geometry_model={model}_ckpt={checkpoint}.pkl"
FMRI_FIT_DIR_TEMPLATE = "{model}_ckpt{checkpoint}_sentembed-last-tok"
FMRI_FIT_FILE_TEMPLATE = "CV-k-5_layer={layer}.pkl"


def get_cluster_outdir(model):
    """Return cluster analysis output directory for the model"""
    outdir = os.path.join(BASE_DIR, "cluster_analysis", "draft1_v2", model)
    os.makedirs(outdir, exist_ok=True)
    return outdir


def get_cluster_outpath(model, fname):
    """Return full path for cluster analysis output file"""
    return os.path.join(get_cluster_outdir(model), fname)

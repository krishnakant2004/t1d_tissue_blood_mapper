"""
Configuration for T1D Few-Shot GNN Project
Central place for all hyperparameters, paths, and constants.
"""

import os
import torch

# ============================================================================
# Paths
# ============================================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "datasets")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

# Create directories
for d in [DATA_DIR, OUTPUT_DIR, CHECKPOINT_DIR, FIGURES_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================================
# Device
# ============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# Data Parameters
# ============================================================================
# GEO accession for Fasolino et al. 2022 (T1D pancreatic islets)
GEO_ACCESSION = "GSE148073"
RAW_DATA_FILE = os.path.join(DATA_DIR, "pancreas_t1d.h5ad")

# Preprocessing
MIN_GENES_PER_CELL = 200       # Filter cells with < 200 genes
MIN_CELLS_PER_GENE = 3         # Filter genes expressed in < 3 cells
N_TOP_GENES = 2000             # Number of highly variable genes
LR_EXPRESSION_THRESHOLD = 1.0  # Ligand/receptor expression threshold

# Sampling
N_IMMUNE_CELLS_SAMPLE = 5000   # Immune cells to sample per analysis
N_BETA_CELLS_SAMPLE = 500      # Beta cells to sample per analysis

# ============================================================================
# Cell Type Markers (for annotation)
# ============================================================================
CELL_TYPE_MARKERS = {
    "Beta":        ["INS", "MAFA", "NKX6-1", "PDX1", "SLC30A8"],
    "Alpha":       ["GCG", "ARX", "IRX2"],
    "Delta":       ["SST", "HHEX"],
    "T_cell":      ["CD3D", "CD3E", "CD3G", "CD2", "TRAC"],
    "CD8_T_cell":  ["CD8A", "CD8B", "GZMB", "PRF1"],
    "CD4_T_cell":  ["CD4", "IL7R", "FOXP3"],
    "Macrophage":  ["CD68", "CD14", "CSF1R", "ITGAM"],
    "NK_cell":     ["NKG7", "GNLY", "KLRD1"],
    "B_cell":      ["CD19", "MS4A1", "CD79A"],
    "Dendritic":   ["FCER1A", "CD1C", "CLEC10A"],
}

# Immune cell types (for graph construction)
IMMUNE_CELL_TYPES = [
    "T_cell", "CD8_T_cell", "CD4_T_cell",
    "Macrophage", "NK_cell", "B_cell", "Dendritic"
]

# ============================================================================
# Beta Cell State Signatures (stress markers)
# ============================================================================
BETA_STRESS_GENES = {
    "er_stress":    ["DDIT3", "HSPA5", "ATF4", "XBP1", "EIF2AK3"],
    "apoptosis":    ["BAX", "BCL2", "CASP3", "CASP9", "BID", "FAS"],
    "inflammation": ["CXCL10", "STAT1", "IRF1", "NFKB1", "TNFAIP3"],
    "insulin_prod": ["INS", "IAPP", "PCSK1", "PCSK2", "CPE"],
}

BETA_STATES = ["Healthy", "Stressed", "Dysfunctional", "Apoptotic"]
N_CLASSES = len(BETA_STATES)

# ============================================================================
# Model Hyperparameters
# ============================================================================
# GAT Encoder
GAT_INPUT_DIM = N_TOP_GENES     # Input feature dimension
GAT_HIDDEN_DIM = 256            # Hidden layer dimension
GAT_EMBED_DIM = 128             # Output embedding dimension
GAT_NUM_HEADS = 4               # Number of attention heads
GAT_NUM_LAYERS = 3              # Number of GAT layers
GAT_DROPOUT = 0.3               # Dropout rate

# Few-Shot Learning
K_SHOT = 5                      # Support examples per class
N_QUERY = 10                    # Query examples per class
N_WAY = N_CLASSES               # Number of classes (4-way)

# Training
N_EPISODES = 1000               # Number of training episodes
N_EVAL_EPISODES = 100           # Number of evaluation episodes
LEARNING_RATE = 0.001           # Adam learning rate
WEIGHT_DECAY = 1e-5             # L2 regularization
PATIENCE = 50                   # Early stopping patience
LOG_INTERVAL = 50               # Print every N episodes

# ============================================================================
# Random Seeds
# ============================================================================
SEED = 42

# ============================================================================
# Visualization
# ============================================================================
FIGSIZE = (14, 10)
DPI = 300
COLOR_PALETTE = {
    "Healthy":       "#10b981",
    "Stressed":      "#fbbf24",
    "Dysfunctional": "#f97316",
    "Apoptotic":     "#ef4444",
    "baseline":      "#94a3b8",
    "ours":          "#6366f1",
}

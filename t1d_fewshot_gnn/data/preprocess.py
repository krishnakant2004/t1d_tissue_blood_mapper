"""
Preprocessing pipeline for scRNA-seq data.

Steps:
1. Quality control (filter low-quality cells/genes)
2. Log-normalization and scaling
3. Highly variable gene (HVG) selection
4. Cell type annotation using marker genes
5. Beta cell state labeling using stress signatures
6. Smart sampling for computational feasibility
"""

import os
import sys
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    MIN_GENES_PER_CELL, MIN_CELLS_PER_GENE, N_TOP_GENES,
    CELL_TYPE_MARKERS, IMMUNE_CELL_TYPES, BETA_STRESS_GENES, BETA_STATES,
    N_IMMUNE_CELLS_SAMPLE, N_BETA_CELLS_SAMPLE, SEED,
)

np.random.seed(SEED)


def quality_control(adata):
    """Filter low-quality cells and genes."""
    print("\n  [QC] Quality control...")
    n_before = adata.shape[0]

    # Compute QC metrics
    sc.pp.calculate_qc_metrics(adata, inplace=True)

    # Filter cells with too few genes
    sc.pp.filter_cells(adata, min_genes=MIN_GENES_PER_CELL)
    # Filter genes expressed in too few cells
    sc.pp.filter_genes(adata, min_cells=MIN_CELLS_PER_GENE)

    n_after = adata.shape[0]
    print(f"    Cells: {n_before} -> {n_after} ({n_before - n_after} removed)")
    print(f"    Genes: {adata.shape[1]} remaining")

    return adata


def normalize_and_log(adata):
    """Log-normalize and scale to unit variance."""
    print("  [NORM] Normalizing...")

    # Store raw counts
    if adata.raw is None:
        adata.raw = adata.copy()

    # Normalize to 10,000 counts per cell
    sc.pp.normalize_total(adata, target_sum=1e4)

    # Log transform
    sc.pp.log1p(adata)

    # Scale to unit variance (clip at 10)
    sc.pp.scale(adata, max_value=10)

    print(f"    Normalized, log-transformed, and scaled")
    return adata


def select_hvg(adata, n_top_genes=N_TOP_GENES):
    """Select highly variable genes."""
    print(f"  [HVG] Selecting top {n_top_genes} highly variable genes...")

    # For synthetic data that's already been scaled, we work with what we have
    n_available = adata.shape[1]
    if n_available <= n_top_genes:
        print(f"    Using all {n_available} genes (fewer than {n_top_genes})")
        return adata

    try:
        # Use raw data for HVG selection if available
        adata_raw = adata.raw.to_adata() if adata.raw is not None else adata.copy()
        sc.pp.highly_variable_genes(adata_raw, n_top_genes=min(n_top_genes, n_available))
        adata.var['highly_variable'] = adata_raw.var['highly_variable']
        adata = adata[:, adata.var['highly_variable']].copy()
    except Exception:
        # Fallback: select by variance
        gene_vars = np.var(adata.X if isinstance(adata.X, np.ndarray)
                          else adata.X.toarray(), axis=0)
        top_idx = np.argsort(gene_vars)[-n_top_genes:]
        adata = adata[:, top_idx].copy()

    print(f"    Selected {adata.shape[1]} genes")
    return adata


def annotate_cell_types(adata):
    """
    Annotate cell types using marker gene expression.
    If 'cell_type' already exists (synthetic data), validate it.
    """
    print("  [ANNOTATE] Annotating cell types...")

    if "cell_type" in adata.obs.columns:
        ct_counts = adata.obs["cell_type"].value_counts()
        print(f"    Cell types already annotated:")
        for ct, count in ct_counts.items():
            print(f"      {ct}: {count}")
        return adata

    # Score each cell for each cell type based on marker expression
    gene_names = list(adata.var_names)
    n_cells = adata.shape[0]
    X = adata.X if isinstance(adata.X, np.ndarray) else adata.X.toarray()

    scores = {}
    for ctype, markers in CELL_TYPE_MARKERS.items():
        available_markers = [m for m in markers if m in gene_names]
        if available_markers:
            marker_indices = [gene_names.index(m) for m in available_markers]
            scores[ctype] = X[:, marker_indices].mean(axis=1)
        else:
            scores[ctype] = np.zeros(n_cells)

    # Assign cell type with highest marker score
    score_df = pd.DataFrame(scores, index=adata.obs_names)
    adata.obs["cell_type"] = score_df.idxmax(axis=1)

    ct_counts = adata.obs["cell_type"].value_counts()
    print(f"    Annotated cell types:")
    for ct, count in ct_counts.items():
        print(f"      {ct}: {count}")

    return adata


def label_beta_states(adata):
    """
    Label beta cell functional states based on stress gene signatures.
    States: Healthy, Stressed, Dysfunctional, Apoptotic
    """
    print("  [LABEL] Labeling beta cell states...")

    if "beta_state" in adata.obs.columns:
        # Already labeled (e.g., synthetic data)
        beta_mask = adata.obs["cell_type"] == "Beta"
        state_counts = adata.obs.loc[beta_mask, "beta_state"].value_counts()
        print(f"    Beta states already labeled:")
        for state, count in state_counts.items():
            print(f"      {state}: {count}")
        return adata

    gene_names = list(adata.var_names)
    X = adata.X if isinstance(adata.X, np.ndarray) else adata.X.toarray()

    beta_mask = adata.obs["cell_type"] == "Beta"
    beta_indices = np.where(beta_mask)[0]

    if len(beta_indices) == 0:
        print("    WARNING: No beta cells found!")
        adata.obs["beta_state"] = "N/A"
        return adata

    # Compute stress scores for beta cells
    stress_scores = {}
    for category, genes in BETA_STRESS_GENES.items():
        available = [g for g in genes if g in gene_names]
        if available:
            indices = [gene_names.index(g) for g in available]
            stress_scores[category] = X[beta_indices][:, indices].mean(axis=1)
        else:
            stress_scores[category] = np.zeros(len(beta_indices))

    # Composite stress score
    er_stress = stress_scores.get("er_stress", np.zeros(len(beta_indices)))
    apoptosis = stress_scores.get("apoptosis", np.zeros(len(beta_indices)))
    inflammation = stress_scores.get("inflammation", np.zeros(len(beta_indices)))
    insulin = stress_scores.get("insulin_prod", np.zeros(len(beta_indices)))

    total_stress = er_stress + apoptosis + inflammation

    # Classify based on thresholds
    states = []
    q25, q50, q75 = np.percentile(total_stress, [25, 50, 75])

    for i in range(len(beta_indices)):
        s = total_stress[i]
        if s <= q25:
            states.append("Healthy")
        elif s <= q50:
            states.append("Stressed")
        elif s <= q75:
            states.append("Dysfunctional")
        else:
            states.append("Apoptotic")

    # Assign labels
    adata.obs["beta_state"] = "N/A"
    for i, idx in enumerate(beta_indices):
        adata.obs.iloc[idx, adata.obs.columns.get_loc("beta_state")] = states[i]

    state_counts = pd.Series(states).value_counts()
    print(f"    Labeled {len(beta_indices)} beta cells:")
    for state in BETA_STATES:
        count = state_counts.get(state, 0)
        print(f"      {state}: {count}")

    return adata


def smart_sample(adata, n_immune=N_IMMUNE_CELLS_SAMPLE, n_beta=N_BETA_CELLS_SAMPLE):
    """
    Smart sampling: subsample to manageable size while preserving
    class balance and cell type diversity.
    """
    print(f"  [SAMPLE] Smart sampling (immune={n_immune}, beta={n_beta})...")

    immune_mask = adata.obs["cell_type"].isin(IMMUNE_CELL_TYPES)
    beta_mask = adata.obs["cell_type"] == "Beta"

    # Sample immune cells (stratified by subtype)
    immune_indices = np.where(immune_mask)[0]
    if len(immune_indices) > n_immune:
        # Stratified sampling by immune subtype
        sampled_immune = []
        immune_types = adata.obs.loc[immune_mask, "cell_type"].unique()
        per_type = n_immune // len(immune_types)
        for itype in immune_types:
            type_indices = np.where(
                (adata.obs["cell_type"] == itype).values
            )[0]
            n_sample = min(per_type, len(type_indices))
            sampled = np.random.choice(type_indices, n_sample, replace=False)
            sampled_immune.extend(sampled)
        immune_indices = np.array(sampled_immune[:n_immune])
    print(f"    Immune cells: {len(immune_indices)}")

    # Sample beta cells (stratified by state)
    beta_indices = np.where(beta_mask)[0]
    if len(beta_indices) > n_beta:
        sampled_beta = []
        for state in BETA_STATES:
            state_indices = np.where(
                (adata.obs["beta_state"] == state).values
            )[0]
            n_sample = min(n_beta // len(BETA_STATES), len(state_indices))
            if n_sample > 0:
                sampled = np.random.choice(state_indices, n_sample, replace=False)
                sampled_beta.extend(sampled)
        beta_indices = np.array(sampled_beta[:n_beta])
    print(f"    Beta cells: {len(beta_indices)}")

    # Combine
    all_indices = np.concatenate([immune_indices, beta_indices])
    adata_sampled = adata[all_indices].copy()

    print(f"    Total sampled: {adata_sampled.shape[0]} cells")
    return adata_sampled


def preprocess_pipeline(adata):
    """
    Run the full preprocessing pipeline.
    Returns preprocessed AnnData ready for graph construction.
    """
    print("\n" + "=" * 60)
    print("[PREPROCESS] Running preprocessing pipeline")
    print("=" * 60)

    adata = quality_control(adata)
    adata = normalize_and_log(adata)
    adata = select_hvg(adata)
    adata = annotate_cell_types(adata)
    adata = label_beta_states(adata)
    adata = smart_sample(adata)

    print(f"\n  Final dataset: {adata.shape[0]} cells × {adata.shape[1]} genes")
    return adata


if __name__ == "__main__":
    from download_data import load_or_create_data
    adata = load_or_create_data(force_synthetic=True)
    adata = preprocess_pipeline(adata)
    print(f"\nPreprocessed shape: {adata.shape}")

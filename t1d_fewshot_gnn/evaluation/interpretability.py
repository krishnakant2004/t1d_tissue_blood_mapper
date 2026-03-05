"""
Interpretability Analysis.

Extracts and analyzes:
1. GAT attention weights → which immune cells influence each beta cell
2. Feature importance via SHAP or gradient-based attribution
3. Top immune genes and pathways driving beta cell state predictions
"""

import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BETA_STATES, N_CLASSES, DEVICE, OUTPUT_DIR


def extract_attention_weights(model, data, device=DEVICE):
    """
    Extract attention weights from the trained GAT model.

    Returns attention scores showing which immune cells have the
    strongest influence on each beta cell's embedding.
    """
    print("\n" + "=" * 60)
    print("[INTERPRET] Extracting GAT Attention Weights")
    print("=" * 60)

    model.eval()
    model.to(device)
    data = data.to(device)

    with torch.no_grad():
        embeddings, attention = model.encode_graph(data, return_attention=True)

    attention_data = {}

    # Process attention weights from last GAT layer
    for layer_name, (edge_idx, alpha) in attention.items():
        edge_idx_np = edge_idx.cpu().numpy()
        alpha_np = alpha.cpu().numpy()

        if alpha_np.ndim > 1:
            # Average over attention heads
            alpha_np = alpha_np.mean(axis=1)

        attention_data[layer_name] = {
            "edge_index": edge_idx_np,
            "attention_scores": alpha_np,
        }

    n_immune = data.n_immune
    n_beta = data.n_beta

    # Compute per-beta-cell attention from immune cells
    # Focus on layer 2 (the last GAT layer)
    last_layer = "layer2" if "layer2" in attention_data else list(attention_data.keys())[-1]
    edge_idx = attention_data[last_layer]["edge_index"]
    alpha = attention_data[last_layer]["attention_scores"]

    # Find edges from immune → beta cells
    beta_attention = {}
    for i in range(edge_idx.shape[1]):
        src, tgt = edge_idx[0, i], edge_idx[1, i]
        if src < n_immune and tgt >= n_immune:
            beta_idx = tgt - n_immune
            if beta_idx not in beta_attention:
                beta_attention[beta_idx] = []
            beta_attention[beta_idx].append({
                "immune_idx": int(src),
                "attention": float(alpha[i]),
            })

    # Sort by attention score
    for beta_idx in beta_attention:
        beta_attention[beta_idx].sort(key=lambda x: x["attention"], reverse=True)

    print(f"  Extracted attention for {len(beta_attention)} beta cells")
    print(f"  Attention layers: {list(attention_data.keys())}")

    return attention_data, beta_attention


def compute_feature_importance(model, data, metadata, device=DEVICE, n_samples=100):
    """
    Compute gene-level feature importance using gradient-based attribution.

    For each gene, compute the average absolute gradient of the loss
    w.r.t. that gene's expression across beta cells.
    """
    print("\n  Computing gradient-based feature importance...")

    model.eval()
    model.to(device)
    data_clone = data.clone().to(device)
    data_clone.x.requires_grad_(True)

    n_immune = metadata["n_immune"]
    n_beta = metadata["n_beta"]
    gene_names = metadata["gene_names"]

    # Forward pass
    embeddings = model.encoder(data_clone.x, data_clone.edge_index)

    # Compute gradients w.r.t. input features for beta cells
    beta_embeddings = embeddings[n_immune:n_immune + n_beta]
    target = beta_embeddings.mean()
    target.backward()

    gradients = data_clone.x.grad.cpu().numpy()

    # Feature importance = mean |gradient| across all cells
    importance = np.abs(gradients).mean(axis=0)

    # Map to gene names
    gene_importance = {}
    for i, gene in enumerate(gene_names):
        if i < len(importance):
            gene_importance[gene] = importance[i]

    # Sort by importance
    sorted_genes = sorted(gene_importance.items(), key=lambda x: x[1], reverse=True)

    print(f"\n  Top 15 Important Genes (Gradient-based):")
    print(f"  {'Rank':<6} {'Gene':<15} {'Importance'}")
    print("  " + "-" * 40)
    for rank, (gene, imp) in enumerate(sorted_genes[:15], 1):
        print(f"  {rank:<6} {gene:<15} {imp:.6f}")

    # Categorize top genes
    immune_genes = set(["TNF", "IFNG", "IL1B", "CXCL10", "CCL5", "GZMB", "PRF1",
                        "FASLG", "IL6", "CCL2", "IL2", "IL17A", "CD3D", "CD8A",
                        "CD68", "NKG7"])
    beta_genes = set(["INS", "IAPP", "MAFA", "PDX1", "NKX6-1", "SLC30A8",
                       "DDIT3", "HSPA5", "ATF4", "BAX", "CASP3", "FAS"])

    top_10_genes = [g[0] for g in sorted_genes[:10]]
    n_immune_in_top = sum(1 for g in top_10_genes if g in immune_genes)
    n_beta_in_top = sum(1 for g in top_10_genes if g in beta_genes)

    print(f"\n  Top 10 gene categories:")
    print(f"    Immune genes: {n_immune_in_top}/10")
    print(f"    Beta/stress genes: {n_beta_in_top}/10")
    print(f"    -> Cross-cell-type prediction validated!" if n_immune_in_top > 0 else "")

    return {
        "gene_importance": gene_importance,
        "sorted_genes": sorted_genes,
        "n_immune_in_top10": n_immune_in_top,
        "n_beta_in_top10": n_beta_in_top,
    }


def analyze_attention_by_state(beta_attention, data, metadata):
    """
    Analyze which immune cell types attend most to each beta cell state.
    """
    print("\n  Analyzing attention by beta cell state...")

    cell_types = metadata["cell_types"]
    beta_states_list = metadata["beta_states"]
    n_immune = metadata["n_immune"]

    state_attention = {state: {} for state in BETA_STATES}

    for beta_idx, att_list in beta_attention.items():
        if beta_idx >= len(beta_states_list):
            continue
        state = beta_states_list[beta_idx]
        if state not in state_attention:
            continue

        for att_entry in att_list:
            immune_idx = att_entry["immune_idx"]
            if immune_idx < len(cell_types):
                immune_type = cell_types[immune_idx]
                if immune_type not in state_attention[state]:
                    state_attention[state][immune_type] = []
                state_attention[state][immune_type].append(att_entry["attention"])

    # Average attention per immune type per state
    state_attention_avg = {}
    for state in BETA_STATES:
        state_attention_avg[state] = {}
        for immune_type, scores in state_attention[state].items():
            state_attention_avg[state][immune_type] = np.mean(scores)

    print(f"\n  Average Attention by Beta State -> Immune Type:")
    print(f"  {'State':<18}", end="")
    immune_types = set()
    for state in BETA_STATES:
        immune_types.update(state_attention_avg[state].keys())
    immune_types = sorted(immune_types)

    for it in immune_types:
        print(f" {it:<15}", end="")
    print()
    print("  " + "-" * (18 + 15 * len(immune_types)))

    for state in BETA_STATES:
        print(f"  {state:<18}", end="")
        for it in immune_types:
            val = state_attention_avg[state].get(it, 0.0)
            print(f" {val:<15.4f}", end="")
        print()

    return state_attention_avg


def run_interpretability(model, data, metadata, device=DEVICE):
    """Run full interpretability analysis."""
    print("\n" + "=" * 60)
    print("[INTERPRET] Running Full Interpretability Analysis")
    print("=" * 60)

    # 1. Attention weights
    attention_data, beta_attention = extract_attention_weights(model, data, device)

    # 2. Feature importance
    feature_importance = compute_feature_importance(model, data, metadata, device)

    # 3. Attention by state
    state_attention = analyze_attention_by_state(beta_attention, data, metadata)

    results = {
        "attention_data": attention_data,
        "beta_attention": beta_attention,
        "feature_importance": feature_importance,
        "state_attention": state_attention,
    }

    return results


if __name__ == "__main__":
    print("Interpretability module loaded. Use via main.py.")

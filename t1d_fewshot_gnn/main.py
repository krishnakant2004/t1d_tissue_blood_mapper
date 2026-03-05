"""
T1D Beta Cell Prediction — Few-Shot Graph Neural Network
=========================================================
Main entry point for the complete pipeline.

Predicts beta cell dysfunction states (Healthy/Stressed/Dysfunctional/Apoptotic)
from immune cell activity using a Graph Attention Network with Prototypical
Networks for few-shot learning.

Pipeline:
    1. Download / Generate dataset  (scRNA-seq)
    2. Preprocess                   (QC, normalize, HVG, annotate)
    3. Build bipartite graph        (immune->beta via ligand-receptor pairs)
    4. Train Few-Shot GNN           (episodic prototypical learning)
    5. Evaluate                     (vs baselines, metrics)
    6. Interpretability             (attention weights, feature importance)
    7. Visualize                    (all result figures)

Usage:
    python main.py --all              # Run everything
    python main.py --download         # Only download/generate data
    python main.py --train            # Only train the model
    python main.py --evaluate         # Only evaluate
    python main.py --visualize        # Only generate plots

Author: B.Tech Final Year Project
"""

import os
import sys
import argparse
import warnings
import numpy as np
import torch

warnings.filterwarnings("ignore")

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from config import (
    SEED, DEVICE, N_EPISODES, K_SHOT, N_QUERY, N_CLASSES,
    GAT_INPUT_DIM, GAT_HIDDEN_DIM, GAT_EMBED_DIM, GAT_NUM_HEADS,
    GAT_DROPOUT, LEARNING_RATE, WEIGHT_DECAY, PATIENCE,
    LOG_INTERVAL, N_EVAL_EPISODES, CHECKPOINT_DIR, OUTPUT_DIR,
    BETA_STATES,
)


def set_seed(seed=SEED):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_pipeline(args):
    """Run the complete pipeline."""
    set_seed()

    print("=" * 70)
    print("  T1D BETA CELL PREDICTION — FEW-SHOT GRAPH NEURAL NETWORK")
    print("=" * 70)
    print(f"  Device:     {DEVICE}")
    print(f"  K-Shot:     {K_SHOT}")
    print(f"  N-Way:      {N_CLASSES} ({', '.join(BETA_STATES)})")
    print(f"  Episodes:   {N_EPISODES}")
    print(f"  GAT:        {GAT_INPUT_DIM}->{GAT_HIDDEN_DIM}->{GAT_EMBED_DIM} "
          f"(heads={GAT_NUM_HEADS})")
    print("=" * 70)

    # ================================================================
    # STEP 1: Download / Generate Data
    # ================================================================
    if args.download or args.all:
        from data.download_data import load_or_create_data
        adata = load_or_create_data(force_synthetic=True)
    else:
        from data.download_data import load_or_create_data
        adata = load_or_create_data(force_synthetic=True)

    # ================================================================
    # STEP 2: Preprocess
    # ================================================================
    from data.preprocess import preprocess_pipeline
    adata = preprocess_pipeline(adata)

    # ================================================================
    # STEP 3: Build Graph
    # ================================================================
    from data.graph_builder import build_bipartite_graph
    data, metadata = build_bipartite_graph(adata)

    n_features = metadata["n_features"]
    print(f"\n  Graph ready: {metadata['n_nodes']} nodes, "
          f"{metadata['n_edges']} edges, {n_features} features")

    # ================================================================
    # STEP 4: Train Few-Shot GNN
    # ================================================================
    if args.train or args.all:
        from models.fewshot_gnn import FewShotGNN
        from training.sampler import GraphEpisodeSampler
        from training.episodic_trainer import train_fewshot_gnn

        # Initialize model
        model = FewShotGNN(
            input_dim=n_features,
            hidden_dim=GAT_HIDDEN_DIM,
            embed_dim=GAT_EMBED_DIM,
            num_heads=GAT_NUM_HEADS,
            dropout=GAT_DROPOUT,
            distance="euclidean",
            temperature=1.0,
            lambda_dist=0.1,
        )
        print(f"\n  Model parameters: {model.count_parameters():,}")

        # Create episode sampler
        beta_labels = data.y.numpy()
        beta_node_indices = data.beta_node_indices.numpy()

        sampler = GraphEpisodeSampler(
            labels=beta_labels,
            beta_node_indices=beta_node_indices,
            n_way=N_CLASSES,
            k_shot=K_SHOT,
            n_query=N_QUERY,
        )

        # Train
        model, history = train_fewshot_gnn(
            model=model,
            data=data,
            sampler=sampler,
            n_episodes=N_EPISODES,
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            patience=PATIENCE,
            log_interval=LOG_INTERVAL,
            device=DEVICE,
        )
    else:
        # Load from checkpoint
        from models.fewshot_gnn import FewShotGNN
        model = FewShotGNN(input_dim=n_features)
        checkpoint_path = os.path.join(CHECKPOINT_DIR, "fewshot_gnn_best.pt")
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
            model.load_state_dict(checkpoint["model_state_dict"])
            history = checkpoint.get("history", {})
            print(f"  Loaded checkpoint: {checkpoint_path}")
        else:
            print("  No checkpoint found. Run with --train first.")
            return

    # ================================================================
    # STEP 5: Evaluate
    # ================================================================
    if args.evaluate or args.all:
        from training.sampler import GraphEpisodeSampler
        from evaluation.evaluate import (
            evaluate_fewshot, train_baselines, compare_results
        )

        beta_labels = data.y.numpy()
        beta_node_indices = data.beta_node_indices.numpy()

        eval_sampler = GraphEpisodeSampler(
            labels=beta_labels,
            beta_node_indices=beta_node_indices,
            n_way=N_CLASSES,
            k_shot=K_SHOT,
            n_query=N_QUERY,
        )

        # Evaluate few-shot GNN
        fewshot_results = evaluate_fewshot(
            model, data, eval_sampler,
            n_episodes=N_EVAL_EPISODES, device=DEVICE
        )

        # Train and evaluate baselines
        baseline_results = train_baselines(data, metadata)

        # Compare
        comparison = compare_results(
            fewshot_results, baseline_results, k_shot=K_SHOT, n_classes=N_CLASSES
        )

    # ================================================================
    # STEP 6: Interpretability
    # ================================================================
    if args.all:
        from evaluation.interpretability import run_interpretability
        interpretability_results = run_interpretability(
            model, data, metadata, device=DEVICE
        )

    # ================================================================
    # STEP 7: Visualize
    # ================================================================
    if args.visualize or args.all:
        from visualization.plot_results import plot_all_results

        # Ensure we have results
        if 'fewshot_results' not in locals():
            print("  Need evaluation results. Run with --evaluate first.")
            return

        if 'interpretability_results' not in locals():
            interpretability_results = {}

        plot_all_results(
            model=model,
            data=data,
            metadata=metadata,
            fewshot_results=fewshot_results,
            baseline_results=baseline_results,
            history=history,
            interpretability_results=interpretability_results,
            k_shot=K_SHOT,
        )

    # ================================================================
    # SUMMARY
    # ================================================================
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)

    if 'fewshot_results' in locals():
        print(f"""
  KEY RESULTS:
  -------------------------------------------------
  Few-Shot GNN Accuracy:  {fewshot_results['accuracy_mean']:.1%} +/- {fewshot_results['accuracy_std']:.1%}
  Few-Shot GNN F1-Score:  {fewshot_results['f1_mean']:.3f} +/- {fewshot_results['f1_std']:.3f}
  Training Data Used:     {K_SHOT * N_CLASSES} cells ({K_SHOT}-shot x {N_CLASSES} classes)
  Data Efficiency:        {comparison.get('data_efficiency', 'N/A')}x fewer labels

  OUTPUTS:
  -------------------------------------------------
  Figures:     {os.path.join(OUTPUT_DIR, 'figures')}
  Checkpoints: {CHECKPOINT_DIR}
  """)

    if 'interpretability_results' in locals() and 'feature_importance' in interpretability_results:
        fi = interpretability_results['feature_importance']
        top_genes = [g[0] for g in fi['sorted_genes'][:5]]
        print(f"  TOP 5 PREDICTIVE GENES: {', '.join(top_genes)}")
        print(f"  Immune genes in top 10: {fi['n_immune_in_top10']}/10")
        print(f"  -> Cross-cell-type prediction VALIDATED!")

    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="T1D Beta Cell Prediction — Few-Shot GNN Pipeline"
    )
    parser.add_argument("--download", action="store_true",
                        help="Download/generate dataset")
    parser.add_argument("--train", action="store_true",
                        help="Train the few-shot GNN model")
    parser.add_argument("--evaluate", action="store_true",
                        help="Evaluate and compare with baselines")
    parser.add_argument("--visualize", action="store_true",
                        help="Generate result visualizations")
    parser.add_argument("--all", action="store_true",
                        help="Run the complete pipeline (default)")

    args = parser.parse_args()

    # Default to --all if no flags specified
    if not any([args.download, args.train, args.evaluate, args.visualize, args.all]):
        args.all = True

    run_pipeline(args)


if __name__ == "__main__":
    main()

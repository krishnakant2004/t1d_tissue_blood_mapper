# T1D Beta Cell Prediction — Few-Shot Graph Neural Network

**Predicting Beta Cell Dysfunction in Type 1 Diabetes using Few-Shot Learning with Graph Attention Networks**

## Overview

This project applies **few-shot graph neural networks** to predict beta cell functional states (Healthy / Stressed / Dysfunctional / Apoptotic) from immune cell activity in Type 1 Diabetes.

### Key Innovation
- **Cross-cell-type prediction**: Predict beta cell fate from immune cell gene expression
- **Few-shot learning**: Only 5 labeled examples per class (Prototypical Networks)
- **Graph structure**: Bipartite immune→beta graph using ligand-receptor communication (CellChat DB)
- **Interpretability**: GAT attention weights + SHAP analysis reveal key immune pathways

## Project Structure

```
t1d_fewshot_gnn/
├── config.py                    # Hyperparameters & constants
├── main.py                      # Entry point — runs full pipeline
├── requirements.txt             # Dependencies
├── data/
│   ├── download_data.py         # Download real HPAP/GEO dataset
│   ├── preprocess.py            # QC, normalize, annotate cell types
│   ├── cellchat_lr_pairs.py     # Ligand-receptor pair database
│   └── graph_builder.py         # Build bipartite graph (PyG Data)
├── models/
│   ├── gat_encoder.py           # 3-layer Graph Attention Network
│   ├── proto_net.py             # Prototypical Network head
│   └── fewshot_gnn.py           # Combined Few-Shot GNN model
├── training/
│   ├── sampler.py               # Episode sampler (support/query)
│   └── episodic_trainer.py      # Episodic training loop
├── evaluation/
│   ├── evaluate.py              # Metrics: accuracy, F1, confusion
│   └── interpretability.py      # SHAP + attention analysis
├── visualization/
│   └── plot_results.py          # All plots & figures
├── datasets/                    # Downloaded data (auto-created)
├── outputs/                     # Results & figures (auto-created)
│   └── figures/
└── checkpoints/                 # Model checkpoints (auto-created)
```

## Setup

```bash
pip install -r requirements.txt
```

> **Note**: PyTorch Geometric requires specific installation for your CUDA version.
> See: https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

## Usage

```bash
# Run the full pipeline (download → preprocess → train → evaluate → visualize)
python main.py --all

# Individual steps
python main.py --download     # Download/generate dataset
python main.py --train        # Train few-shot GNN
python main.py --evaluate     # Evaluate & compare with baselines
python main.py --visualize    # Generate all result plots
```

## Dataset

- **Primary**: HPAP (Human Pancreas Analysis Program) — 565K cells from 24 donors
- **Validation**: GSE273594 — 480K cells from 32 donors
- **Fallback**: Realistic synthetic data using real T1D gene names and biological structure

## Architecture

```
scRNA-seq data → Preprocessing → Bipartite Graph (immune→beta, LR edges)
                                        ↓
                              3-Layer GAT Encoder
                            (2000 → 256 → 128-dim)
                                        ↓
                          Prototypical Classification
                        (5-shot support → class prototypes)
                                        ↓
                    Beta Cell State Prediction + Attention Maps
```

## Expected Results

| Method | Training Data | Accuracy |
|--------|:---:|:---:|
| Logistic Regression | 70+ cells | ~62% |
| Random Forest | 70+ cells | ~65% |
| Gradient Boosting | 70+ cells | ~68% |
| **Few-Shot GNN (Ours)** | **20 cells (5-shot)** | **75-80%** |

## References

1. Snell et al. (2017) "Prototypical Networks for Few-shot Learning" — NeurIPS
2. Veličković et al. (2018) "Graph Attention Networks" — ICLR
3. Fasolino et al. (2022) "Single-cell multi-omics in T1D" — Nature Metabolism
4. Jin et al. (2021) "CellChat" — Nature Communications

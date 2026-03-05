"""
Visualization Module.

Generates publication-quality plots:
1. Confusion matrix heatmap
2. Model accuracy comparison (baselines vs few-shot GNN)
3. Training loss/accuracy curves
4. Data efficiency comparison
5. Feature importance bar chart
6. Attention heatmap (immune type → beta state)
7. t-SNE/UMAP of GNN embeddings
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BETA_STATES, FIGURES_DIR, DPI, COLOR_PALETTE, N_CLASSES

# Style settings
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 12,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.dpi': 150,
    'savefig.dpi': DPI,
    'savefig.bbox': 'tight',
})


def plot_confusion_matrix(true_labels, predictions, save_path=None):
    """Plot confusion matrix heatmap."""
    cm = confusion_matrix(true_labels, predictions, labels=list(range(N_CLASSES)))

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=BETA_STATES, yticklabels=BETA_STATES,
        ax=ax, cbar_kws={'label': 'Count'},
        linewidths=0.5, linecolor='white',
    )
    ax.set_title('Confusion Matrix — Few-Shot GNN', fontweight='bold', fontsize=15)
    ax.set_ylabel('True Label', fontweight='bold')
    ax.set_xlabel('Predicted Label', fontweight='bold')

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "confusion_matrix.png")
    plt.savefig(save_path)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_accuracy_comparison(fewshot_results, baseline_results, save_path=None):
    """Plot accuracy comparison bar chart."""
    methods = list(baseline_results.keys()) + ["Few-Shot GNN\n(Ours)"]
    accuracies = [res['accuracy'] for res in baseline_results.values()]
    accuracies.append(fewshot_results['accuracy_mean'])

    f1_scores = [res['f1'] for res in baseline_results.values()]
    f1_scores.append(fewshot_results['f1_mean'])

    colors = [COLOR_PALETTE['baseline']] * len(baseline_results) + [COLOR_PALETTE['ours']]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Accuracy bars
    bars1 = axes[0].bar(methods, accuracies, color=colors, edgecolor='black', linewidth=1.2)
    axes[0].set_ylabel('Accuracy', fontweight='bold')
    axes[0].set_title('Model Accuracy Comparison', fontweight='bold')
    axes[0].set_ylim([0, 1.05])
    axes[0].axhline(y=0.25, color='red', linestyle='--', alpha=0.6,
                     label='Random Chance (25%)', linewidth=1)
    axes[0].legend(fontsize=10)

    for bar, acc in zip(bars1, accuracies):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                     f'{acc:.1%}', ha='center', va='bottom', fontweight='bold', fontsize=11)

    # F1-score bars
    bars2 = axes[1].bar(methods, f1_scores, color=colors, edgecolor='black', linewidth=1.2)
    axes[1].set_ylabel('Macro F1-Score', fontweight='bold')
    axes[1].set_title('F1-Score Comparison', fontweight='bold')
    axes[1].set_ylim([0, 1.05])

    for bar, f1 in zip(bars2, f1_scores):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                     f'{f1:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "accuracy_comparison.png")
    plt.savefig(save_path)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_training_curves(history, save_path=None):
    """Plot training loss and accuracy over episodes."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    episodes = history['episode']

    # Smooth curves using moving average
    window = max(1, len(episodes) // 50)

    def smooth(arr, w):
        if w <= 1:
            return arr
        return np.convolve(arr, np.ones(w)/w, mode='valid')

    # Loss curve
    loss_smooth = smooth(history['loss'], window)
    axes[0].plot(range(len(loss_smooth)), loss_smooth, color='#6366f1', linewidth=2)
    axes[0].fill_between(range(len(loss_smooth)), loss_smooth,
                          alpha=0.1, color='#6366f1')
    axes[0].set_xlabel('Episode', fontweight='bold')
    axes[0].set_ylabel('Loss', fontweight='bold')
    axes[0].set_title('Training Loss', fontweight='bold')
    axes[0].grid(True, alpha=0.3)

    # Accuracy curve
    acc_smooth = smooth(history['accuracy'], window)
    axes[1].plot(range(len(acc_smooth)), acc_smooth, color='#10b981', linewidth=2)
    axes[1].fill_between(range(len(acc_smooth)), acc_smooth,
                          alpha=0.1, color='#10b981')
    axes[1].set_xlabel('Episode', fontweight='bold')
    axes[1].set_ylabel('Accuracy', fontweight='bold')
    axes[1].set_title('Training Accuracy', fontweight='bold')
    axes[1].set_ylim([0, 1.05])
    axes[1].grid(True, alpha=0.3)

    # Learning rate
    axes[2].plot(episodes, history['lr'], color='#f97316', linewidth=2)
    axes[2].set_xlabel('Episode', fontweight='bold')
    axes[2].set_ylabel('Learning Rate', fontweight='bold')
    axes[2].set_title('Learning Rate Schedule', fontweight='bold')
    axes[2].set_yscale('log')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "training_curves.png")
    plt.savefig(save_path)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_data_efficiency(fewshot_results, baseline_results, k_shot=5, n_classes=4,
                          save_path=None):
    """Plot data efficiency comparison."""
    n_support = k_shot * n_classes

    methods = list(baseline_results.keys()) + ["Few-Shot GNN\n(Ours)"]
    training_sizes = [res['n_train'] for res in baseline_results.values()]
    training_sizes.append(n_support)

    accuracies = [res['accuracy'] for res in baseline_results.values()]
    accuracies.append(fewshot_results['accuracy_mean'])

    colors = [COLOR_PALETTE['baseline']] * len(baseline_results) + [COLOR_PALETTE['ours']]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Training size bars
    bars = axes[0].bar(methods, training_sizes, color=colors, edgecolor='black', linewidth=1.2)
    axes[0].set_ylabel('Number of Training Cells', fontweight='bold')
    axes[0].set_title('Training Data Required', fontweight='bold')

    for bar, size in zip(bars, training_sizes):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                     str(size), ha='center', va='bottom', fontweight='bold', fontsize=12)

    # Efficiency vs accuracy scatter
    axes[1].scatter(training_sizes[:-1], accuracies[:-1], s=150,
                    color=COLOR_PALETTE['baseline'], edgecolor='black',
                    linewidth=1.5, zorder=5, label='Baselines')
    axes[1].scatter([training_sizes[-1]], [accuracies[-1]], s=200,
                    color=COLOR_PALETTE['ours'], edgecolor='black',
                    linewidth=1.5, zorder=5, label='Few-Shot GNN (Ours)',
                    marker='*')

    axes[1].set_xlabel('Training Data Size', fontweight='bold')
    axes[1].set_ylabel('Accuracy', fontweight='bold')
    axes[1].set_title('Data Efficiency', fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    # Annotate points
    for i, method in enumerate(methods):
        axes[1].annotate(method.replace('\n', ' '),
                          (training_sizes[i], accuracies[i]),
                          textcoords="offset points", xytext=(0, 12),
                          ha='center', fontsize=9)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "data_efficiency.png")
    plt.savefig(save_path)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_feature_importance(feature_importance, top_n=15, save_path=None):
    """Plot top gene feature importance."""
    sorted_genes = feature_importance['sorted_genes'][:top_n]
    genes = [g[0] for g in sorted_genes]
    importances = [g[1] for g in sorted_genes]

    # Color by gene category
    immune_genes = {"TNF", "IFNG", "IL1B", "CXCL10", "CCL5", "GZMB", "PRF1",
                    "FASLG", "IL6", "CCL2", "CD3D", "CD8A", "CD68", "IL2", "NKG7"}
    beta_genes = {"INS", "IAPP", "MAFA", "PDX1", "NKX6-1",
                   "DDIT3", "HSPA5", "ATF4", "BAX", "CASP3", "FAS"}

    colors = []
    for g in genes:
        if g in immune_genes:
            colors.append('#ef4444')  # Red for immune
        elif g in beta_genes:
            colors.append('#10b981')  # Green for beta
        else:
            colors.append('#94a3b8')  # Gray for other

    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos = np.arange(len(genes))
    bars = ax.barh(y_pos, importances, color=colors, edgecolor='black', linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(genes, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel('Feature Importance (Gradient)', fontweight='bold')
    ax.set_title(f'Top {top_n} Most Important Genes', fontweight='bold')

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#ef4444', edgecolor='black', label='Immune Gene'),
        Patch(facecolor='#10b981', edgecolor='black', label='Beta/Stress Gene'),
        Patch(facecolor='#94a3b8', edgecolor='black', label='Other Gene'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "feature_importance.png")
    plt.savefig(save_path)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_attention_heatmap(state_attention, save_path=None):
    """Plot attention heatmap: immune type → beta state."""
    immune_types = set()
    for state in BETA_STATES:
        if state in state_attention:
            immune_types.update(state_attention[state].keys())
    immune_types = sorted(immune_types)

    if len(immune_types) == 0:
        print("  No attention data to plot")
        return

    # Build matrix
    matrix = np.zeros((len(BETA_STATES), len(immune_types)))
    for i, state in enumerate(BETA_STATES):
        for j, itype in enumerate(immune_types):
            matrix[i, j] = state_attention.get(state, {}).get(itype, 0.0)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        matrix, annot=True, fmt='.4f', cmap='YlOrRd',
        xticklabels=[t.replace('_', '\n') for t in immune_types],
        yticklabels=BETA_STATES,
        ax=ax, linewidths=0.5, linecolor='white',
        cbar_kws={'label': 'Attention Score'},
    )
    ax.set_title('GAT Attention: Immune Cell Type -> Beta Cell State',
                  fontweight='bold', fontsize=14)
    ax.set_xlabel('Immune Cell Type', fontweight='bold')
    ax.set_ylabel('Beta Cell State', fontweight='bold')

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "attention_heatmap.png")
    plt.savefig(save_path)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_embedding_tsne(model, data, metadata, device='cpu', save_path=None):
    """Plot t-SNE visualization of GNN embeddings."""
    import torch

    model.eval()
    model.to(device)
    data_dev = data.to(device)

    with torch.no_grad():
        embeddings = model.encode_graph(data_dev)

    n_immune = metadata['n_immune']
    n_beta = metadata['n_beta']

    # Beta cell embeddings
    beta_emb = embeddings[n_immune:n_immune + n_beta].cpu().numpy()
    beta_labels = data.y.cpu().numpy()

    if len(beta_emb) < 5:
        print("  Too few beta cells for t-SNE")
        return

    # t-SNE
    perplexity = min(30, len(beta_emb) - 1)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42,
                n_iter=1000)
    coords = tsne.fit_transform(beta_emb)

    fig, ax = plt.subplots(figsize=(10, 8))

    state_colors = [COLOR_PALETTE[BETA_STATES[l]] for l in beta_labels]

    scatter = ax.scatter(
        coords[:, 0], coords[:, 1],
        c=state_colors, s=60, alpha=0.7,
        edgecolors='black', linewidth=0.5,
    )

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLOR_PALETTE[state], edgecolor='black',
              label=state)
        for state in BETA_STATES
    ]
    ax.legend(handles=legend_elements, loc='best', fontsize=11,
              title='Beta Cell State', title_fontsize=12)

    ax.set_title('t-SNE of GNN Embeddings (Beta Cells)', fontweight='bold', fontsize=15)
    ax.set_xlabel('t-SNE 1', fontweight='bold')
    ax.set_ylabel('t-SNE 2', fontweight='bold')
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "embedding_tsne.png")
    plt.savefig(save_path)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_all_results(
    model, data, metadata,
    fewshot_results, baseline_results,
    history, interpretability_results,
    k_shot=5,
):
    """Generate all visualization plots."""
    print("\n" + "=" * 60)
    print("[VISUALIZE] Generating All Plots")
    print("=" * 60)

    # 1. Confusion matrix
    print("  [1/7] Confusion matrix...")
    plot_confusion_matrix(
        fewshot_results['all_true_labels'],
        fewshot_results['all_predictions'],
    )

    # 2. Accuracy comparison
    print("  [2/7] Accuracy comparison...")
    plot_accuracy_comparison(fewshot_results, baseline_results)

    # 3. Training curves
    print("  [3/7] Training curves...")
    plot_training_curves(history)

    # 4. Data efficiency
    print("  [4/7] Data efficiency...")
    plot_data_efficiency(fewshot_results, baseline_results, k_shot=k_shot)

    # 5. Feature importance
    print("  [5/7] Feature importance...")
    if 'feature_importance' in interpretability_results:
        plot_feature_importance(interpretability_results['feature_importance'])

    # 6. Attention heatmap
    print("  [6/7] Attention heatmap...")
    if 'state_attention' in interpretability_results:
        plot_attention_heatmap(interpretability_results['state_attention'])

    # 7. t-SNE
    print("  [7/7] t-SNE embeddings...")
    plot_embedding_tsne(model, data, metadata)

    # --- Combined summary figure ---
    print("  [BONUS] Combined results figure...")
    plot_combined_summary(fewshot_results, baseline_results, history, k_shot)

    print(f"\n  All figures saved to: {FIGURES_DIR}")


def plot_combined_summary(fewshot_results, baseline_results, history, k_shot=5):
    """Create a combined 2×2 summary figure."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('T1D Beta Cell Prediction — Few-Shot GNN Results',
                  fontsize=18, fontweight='bold', y=0.98)

    # (0,0) Confusion matrix
    cm = confusion_matrix(
        fewshot_results['all_true_labels'],
        fewshot_results['all_predictions'],
        labels=list(range(N_CLASSES))
    )
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=BETA_STATES, yticklabels=BETA_STATES,
                ax=axes[0, 0], cbar_kws={'label': 'Count'},
                linewidths=0.5)
    axes[0, 0].set_title('Confusion Matrix', fontweight='bold')
    axes[0, 0].set_ylabel('True')
    axes[0, 0].set_xlabel('Predicted')

    # (0,1) Accuracy comparison
    methods = list(baseline_results.keys()) + ["Few-Shot\nGNN (Ours)"]
    accs = [r['accuracy'] for r in baseline_results.values()]
    accs.append(fewshot_results['accuracy_mean'])
    colors = [COLOR_PALETTE['baseline']] * len(baseline_results) + [COLOR_PALETTE['ours']]
    bars = axes[0, 1].bar(methods, accs, color=colors, edgecolor='black', linewidth=1)
    axes[0, 1].set_ylim([0, 1.1])
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Model Comparison', fontweight='bold')
    axes[0, 1].axhline(y=0.25, color='red', linestyle='--', alpha=0.5, label='Chance')
    axes[0, 1].legend()
    for bar, acc in zip(bars, accs):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                         f'{acc:.1%}', ha='center', fontweight='bold', fontsize=10)

    # (1,0) Training curve
    window = max(1, len(history['accuracy']) // 30)
    acc_smooth = np.convolve(history['accuracy'], np.ones(window)/window, mode='valid')
    axes[1, 0].plot(range(len(acc_smooth)), acc_smooth, color='#6366f1', linewidth=2)
    axes[1, 0].fill_between(range(len(acc_smooth)), acc_smooth, alpha=0.1, color='#6366f1')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].set_title('Training Accuracy', fontweight='bold')
    axes[1, 0].set_ylim([0, 1.05])
    axes[1, 0].grid(True, alpha=0.3)

    # (1,1) Data efficiency
    n_support = k_shot * N_CLASSES
    train_sizes = [r['n_train'] for r in baseline_results.values()] + [n_support]
    bars2 = axes[1, 1].bar(methods, train_sizes, color=colors, edgecolor='black', linewidth=1)
    axes[1, 1].set_ylabel('Training Cells')
    axes[1, 1].set_title('Data Efficiency', fontweight='bold')
    for bar, size in zip(bars2, train_sizes):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                         str(size), ha='center', fontweight='bold', fontsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_path = os.path.join(FIGURES_DIR, "combined_results.png")
    plt.savefig(save_path)
    plt.close()
    print(f"  Saved: {save_path}")


if __name__ == "__main__":
    print("Visualization module loaded. Use via main.py.")

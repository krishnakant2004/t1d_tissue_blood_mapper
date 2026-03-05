"""
Evaluation Module.

Evaluates the trained Few-Shot GNN:
1. Run N evaluation episodes and average metrics
2. Compute accuracy, F1-score, confusion matrix
3. Compare against baseline models (LogReg, RF, GradientBoosting)
4. Detailed classification report
"""

import os
import sys
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report, precision_score, recall_score,
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import N_EVAL_EPISODES, N_CLASSES, BETA_STATES, DEVICE, SEED


def evaluate_fewshot(model, data, sampler, n_episodes=N_EVAL_EPISODES, device=DEVICE):
    """
    Evaluate the Few-Shot GNN over multiple episodes.

    Returns averaged metrics across episodes.
    """
    print("\n" + "=" * 60)
    print("[EVAL] Evaluating Few-Shot GNN")
    print("=" * 60)

    model.eval()
    model.to(device)
    data = data.to(device)

    all_accuracies = []
    all_f1_scores = []
    all_predictions = []
    all_true_labels = []

    with torch.no_grad():
        for ep in range(n_episodes):
            support_idx, support_lab, query_idx, query_lab = sampler.sample_graph_episode()
            support_idx = support_idx.to(device)
            support_lab = support_lab.to(device)
            query_idx = query_idx.to(device)
            query_lab = query_lab.to(device)

            predictions, probabilities, prototypes = model.predict(
                data, support_idx, support_lab, query_idx, n_classes=N_CLASSES
            )

            preds_np = predictions.cpu().numpy()
            labels_np = query_lab.cpu().numpy()

            acc = accuracy_score(labels_np, preds_np)
            f1 = f1_score(labels_np, preds_np, average='macro', zero_division=0)

            all_accuracies.append(acc)
            all_f1_scores.append(f1)
            all_predictions.extend(preds_np)
            all_true_labels.extend(labels_np)

    # Aggregate metrics
    mean_acc = np.mean(all_accuracies)
    std_acc = np.std(all_accuracies)
    mean_f1 = np.mean(all_f1_scores)
    std_f1 = np.std(all_f1_scores)

    # Overall confusion matrix
    cm = confusion_matrix(
        all_true_labels, all_predictions,
        labels=list(range(N_CLASSES))
    )

    # Classification report
    report = classification_report(
        all_true_labels, all_predictions,
        target_names=BETA_STATES,
        zero_division=0,
    )

    results = {
        "accuracy_mean": mean_acc,
        "accuracy_std": std_acc,
        "f1_mean": mean_f1,
        "f1_std": std_f1,
        "confusion_matrix": cm,
        "classification_report": report,
        "all_predictions": np.array(all_predictions),
        "all_true_labels": np.array(all_true_labels),
        "per_episode_accuracy": all_accuracies,
        "per_episode_f1": all_f1_scores,
    }

    print(f"\n  Few-Shot GNN Results ({n_episodes} episodes):")
    print(f"    Accuracy: {mean_acc:.3f} ± {std_acc:.3f}")
    print(f"    F1-Score: {mean_f1:.3f} ± {std_f1:.3f}")
    print(f"\n  Classification Report:")
    print(report)

    return results


def train_baselines(data, metadata):
    """
    Train baseline models for comparison.
    Uses full data (not few-shot) to show data efficiency advantage.
    """
    print("\n" + "=" * 60)
    print("[BASELINES] Training baseline models")
    print("=" * 60)

    # Extract beta cell features and labels
    n_immune = metadata["n_immune"]
    n_beta = metadata["n_beta"]

    X = data.x.cpu().numpy()
    beta_features = X[n_immune:]  # Beta cell features only
    beta_labels = data.y.cpu().numpy()

    # For baselines, we also create features that include aggregated
    # immune cell info (to match our GNN's advantage)
    # Aggregate immune features per beta cell using edge connections
    edge_index = data.edge_index.cpu().numpy()
    immune_features = X[:n_immune]

    beta_features_enhanced = np.zeros(
        (n_beta, beta_features.shape[1] * 2)
    )
    beta_features_enhanced[:, :beta_features.shape[1]] = beta_features

    for b_idx in range(n_beta):
        graph_b_idx = n_immune + b_idx
        # Find immune cells connected to this beta cell
        connected = edge_index[0, edge_index[1] == graph_b_idx]
        connected = connected[connected < n_immune]  # Only immune nodes
        if len(connected) > 0:
            agg = immune_features[connected].mean(axis=0)
            beta_features_enhanced[b_idx, beta_features.shape[1]:] = agg

    # Train/test split (70/30)
    X_train, X_test, y_train, y_test = train_test_split(
        beta_features_enhanced, beta_labels,
        test_size=0.3, random_state=SEED, stratify=beta_labels,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    baseline_results = {}

    # Logistic Regression
    print("  Training Logistic Regression...")
    lr_model = LogisticRegression(max_iter=2000, random_state=SEED, C=1.0)
    lr_model.fit(X_train_scaled, y_train)
    lr_pred = lr_model.predict(X_test_scaled)
    baseline_results["Logistic Regression"] = {
        "accuracy": accuracy_score(y_test, lr_pred),
        "f1": f1_score(y_test, lr_pred, average='macro', zero_division=0),
        "predictions": lr_pred,
        "true_labels": y_test,
        "n_train": len(X_train),
    }

    # Random Forest
    print("  Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=200, random_state=SEED, max_depth=10
    )
    rf_model.fit(X_train_scaled, y_train)
    rf_pred = rf_model.predict(X_test_scaled)
    baseline_results["Random Forest"] = {
        "accuracy": accuracy_score(y_test, rf_pred),
        "f1": f1_score(y_test, rf_pred, average='macro', zero_division=0),
        "predictions": rf_pred,
        "true_labels": y_test,
        "n_train": len(X_train),
        "feature_importances": rf_model.feature_importances_,
    }

    # Gradient Boosting
    print("  Training Gradient Boosting...")
    gb_model = GradientBoostingClassifier(
        n_estimators=200, random_state=SEED, max_depth=5, learning_rate=0.1
    )
    gb_model.fit(X_train_scaled, y_train)
    gb_pred = gb_model.predict(X_test_scaled)
    baseline_results["Gradient Boosting"] = {
        "accuracy": accuracy_score(y_test, gb_pred),
        "f1": f1_score(y_test, gb_pred, average='macro', zero_division=0),
        "predictions": gb_pred,
        "true_labels": y_test,
        "n_train": len(X_train),
    }

    # Print comparison
    print(f"\n  {'Method':<25} {'Train Data':<15} {'Accuracy':<12} {'F1-Score'}")
    print("  " + "-" * 65)
    for name, res in baseline_results.items():
        print(f"  {name:<25} {res['n_train']:<15} "
              f"{res['accuracy']:.3f}{'':<8} {res['f1']:.3f}")

    return baseline_results


def compare_results(fewshot_results, baseline_results, k_shot=5, n_classes=4):
    """Print a comprehensive comparison table."""
    print("\n" + "=" * 70)
    print("RESULTS COMPARISON: Few-Shot GNN vs Baselines")
    print("=" * 70)

    n_support = k_shot * n_classes

    print(f"\n  {'Method':<28} {'Training Data':<20} {'Accuracy':<12} {'F1-Score'}")
    print("  " + "-" * 70)

    for name, res in baseline_results.items():
        print(f"  {name:<28} {res['n_train']} cells{'':<10} "
              f"{res['accuracy']:.3f}{'':<8} {res['f1']:.3f}")

    print(f"  {'Our Few-Shot GNN':<28} {n_support} cells ({k_shot}-shot)"
          f"{'':<4} {fewshot_results['accuracy_mean']:.3f} +/- "
          f"{fewshot_results['accuracy_std']:.3f}  "
          f"{fewshot_results['f1_mean']:.3f} +/- "
          f"{fewshot_results['f1_std']:.3f}")

    print("  " + "-" * 70)

    # Data efficiency
    best_baseline_name = max(baseline_results, key=lambda k: baseline_results[k]['accuracy'])
    best_baseline = baseline_results[best_baseline_name]
    efficiency = best_baseline['n_train'] / n_support

    print(f"\n  [OK] Our method uses {efficiency:.0f}x FEWER labeled cells "
          f"than {best_baseline_name}")
    print(f"  [OK] Few-Shot GNN: {fewshot_results['accuracy_mean']:.1%} accuracy "
          f"with only {n_support} labeled cells")

    return {
        "fewshot": fewshot_results,
        "baselines": baseline_results,
        "data_efficiency": efficiency,
    }


if __name__ == "__main__":
    print("Evaluation module loaded. Use via main.py.")

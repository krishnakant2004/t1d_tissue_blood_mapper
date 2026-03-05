"""
Episodic Training Loop for Few-Shot GNN.

Trains the Few-Shot GNN using episodic meta-learning:
  For each episode:
    1. Sample support (K-shot) and query sets
    2. Encode full graph through GAT
    3. Compute prototypes from support embeddings
    4. Classify query cells by distance to prototypes
    5. Backpropagate loss through the entire GNN

Includes: Adam optimizer, LR scheduler, early stopping, checkpointing.
"""

import os
import sys
import time
import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    N_EPISODES, LEARNING_RATE, WEIGHT_DECAY, PATIENCE,
    LOG_INTERVAL, N_CLASSES, CHECKPOINT_DIR, DEVICE, SEED,
)


def train_fewshot_gnn(
    model,
    data,
    sampler,
    n_episodes=N_EPISODES,
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    patience=PATIENCE,
    log_interval=LOG_INTERVAL,
    device=DEVICE,
):
    """
    Train the Few-Shot GNN with episodic training.

    Args:
        model: FewShotGNN model
        data: PyG Data object (full graph)
        sampler: GraphEpisodeSampler
        n_episodes: Total training episodes
        lr: Learning rate
        weight_decay: L2 regularization
        patience: Early stopping patience
        log_interval: Print every N episodes
        device: torch device

    Returns:
        model: Trained model
        history: Training history dict
    """
    print("\n" + "=" * 60)
    print("[TRAIN] Episodic Few-Shot GNN Training")
    print("=" * 60)
    print(f"  Device: {device}")
    print(f"  Episodes: {n_episodes}")
    print(f"  LR: {lr}, Weight Decay: {weight_decay}")
    print(f"  Patience: {patience}")

    torch.manual_seed(SEED)

    # Move to device
    model = model.to(device)
    data = data.to(device)

    # Optimizer and scheduler
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=patience // 3,
        min_lr=1e-6,
    )

    # Training history
    history = {
        "episode": [],
        "loss": [],
        "ce_loss": [],
        "dist_loss": [],
        "accuracy": [],
        "lr": [],
    }

    # Early stopping
    best_loss = float('inf')
    best_acc = 0.0
    patience_counter = 0
    best_state = None

    print(f"\n  Training started...")
    start_time = time.time()

    for episode in range(1, n_episodes + 1):
        model.train()

        # Sample episode
        support_idx, support_lab, query_idx, query_lab = sampler.sample_graph_episode()
        support_idx = support_idx.to(device)
        support_lab = support_lab.to(device)
        query_idx = query_idx.to(device)
        query_lab = query_lab.to(device)

        # Forward pass
        log_probs, prototypes = model(
            data, support_idx, support_lab, query_idx, n_classes=N_CLASSES
        )

        # Compute loss
        total_loss, ce_loss, dist_loss = model.compute_loss(
            log_probs, query_lab, prototypes
        )

        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        # Compute accuracy
        predictions = log_probs.argmax(dim=1)
        accuracy = (predictions == query_lab).float().mean().item()

        # Update scheduler
        scheduler.step(total_loss.item())

        # Record history
        current_lr = optimizer.param_groups[0]['lr']
        history["episode"].append(episode)
        history["loss"].append(total_loss.item())
        history["ce_loss"].append(ce_loss.item())
        history["dist_loss"].append(dist_loss.item())
        history["accuracy"].append(accuracy)
        history["lr"].append(current_lr)

        # Early stopping check
        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_acc = accuracy
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        # Logging
        if episode % log_interval == 0 or episode == 1:
            elapsed = time.time() - start_time
            avg_loss = np.mean(history["loss"][-log_interval:])
            avg_acc = np.mean(history["accuracy"][-log_interval:])
            print(f"    Episode {episode:4d}/{n_episodes} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"Acc: {avg_acc:.3f} | "
                  f"LR: {current_lr:.6f} | "
                  f"Time: {elapsed:.1f}s")

        # Early stopping
        if patience_counter >= patience:
            print(f"\n  Early stopping at episode {episode} "
                  f"(no improvement for {patience} episodes)")
            break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)

    elapsed = time.time() - start_time
    print(f"\n  Training completed in {elapsed:.1f}s")
    print(f"  Best loss: {best_loss:.4f}")
    print(f"  Best accuracy: {best_acc:.3f}")

    # Save checkpoint
    checkpoint_path = os.path.join(CHECKPOINT_DIR, "fewshot_gnn_best.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
        "best_loss": best_loss,
        "best_acc": best_acc,
    }, checkpoint_path)
    print(f"  Checkpoint saved: {checkpoint_path}")

    return model, history


if __name__ == "__main__":
    print("Episodic trainer module loaded. Use via main.py.")

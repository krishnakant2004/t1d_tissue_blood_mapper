"""
Few-Shot GNN — Combined Model.

Integrates the GAT Encoder with the Prototypical Network:
  1. Encode ALL graph nodes through the GAT (message passing)
  2. Extract embeddings for support/query beta cells
  3. Classify using prototypical distances

This is the main model class used for training and inference.
"""

import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.gat_encoder import GATEncoder
from models.proto_net import PrototypicalNetwork, PrototypicalLoss


class FewShotGNN(nn.Module):
    """
    Few-Shot Graph Neural Network for T1D Beta Cell Prediction.

    Architecture:
        scRNA-seq features → GAT Encoder → 128-dim embeddings
        Support embeddings → Prototype computation
        Query embeddings → Distance-based classification

    Key insight: The entire graph (immune + beta cells) passes through
    the GNN, enabling information flow from immune cells to beta cells
    through the graph attention mechanism. But only beta cell embeddings
    are used for prototypical classification.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim=256,
        embed_dim=128,
        num_heads=4,
        dropout=0.3,
        distance="euclidean",
        temperature=1.0,
        lambda_dist=0.1,
    ):
        super(FewShotGNN, self).__init__()

        # GNN Encoder (shared for all nodes)
        self.encoder = GATEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Prototypical classification head
        self.proto_net = PrototypicalNetwork(
            distance=distance,
            temperature=temperature,
        )

        # Loss function
        self.loss_fn = PrototypicalLoss(lambda_dist=lambda_dist)

        # Store dimensions
        self.input_dim = input_dim
        self.embed_dim = embed_dim

    def encode_graph(self, data, return_attention=False):
        """
        Encode all nodes in the graph.

        Args:
            data: PyG Data object
            return_attention: If True, return attention weights

        Returns:
            embeddings: [n_nodes, embed_dim]
            attention: (optional) dict of attention weights
        """
        return self.encoder(
            data.x, data.edge_index, data.edge_attr,
            return_attention=return_attention
        )

    def forward(
        self,
        data,
        support_indices,
        support_labels,
        query_indices,
        n_classes,
        return_attention=False,
    ):
        """
        Full forward pass: encode → extract → classify.

        Args:
            data: PyG Data object (full graph)
            support_indices: Indices of support beta cells in graph [n_support]
            support_labels: Labels of support cells [n_support]
            query_indices: Indices of query beta cells in graph [n_query]
            n_classes: Number of classes
            return_attention: Whether to return attention weights

        Returns:
            log_probs: [n_query, n_classes]
            prototypes: [n_classes, embed_dim]
            attention: (optional) attention weights dict
        """
        # 1. Encode the entire graph (all nodes, immune + beta)
        if return_attention:
            all_embeddings, attention = self.encode_graph(
                data, return_attention=True
            )
        else:
            all_embeddings = self.encode_graph(data, return_attention=False)
            attention = None

        # 2. Extract support and query embeddings (beta cells only)
        support_embeddings = all_embeddings[support_indices]
        query_embeddings = all_embeddings[query_indices]

        # 3. Prototypical classification
        log_probs, prototypes = self.proto_net(
            support_embeddings, support_labels,
            query_embeddings, n_classes
        )

        if return_attention:
            return log_probs, prototypes, attention
        return log_probs, prototypes

    def compute_loss(self, log_probs, query_labels, prototypes):
        """Compute training loss."""
        return self.loss_fn(log_probs, query_labels, prototypes)

    def predict(self, data, support_indices, support_labels, query_indices, n_classes):
        """
        Make predictions (inference mode).

        Returns:
            predictions: [n_query] predicted class indices
            probabilities: [n_query, n_classes] class probabilities
            prototypes: [n_classes, embed_dim]
        """
        self.eval()
        with torch.no_grad():
            log_probs, prototypes = self.forward(
                data, support_indices, support_labels, query_indices, n_classes
            )
            probabilities = torch.exp(log_probs)
            predictions = log_probs.argmax(dim=1)

        return predictions, probabilities, prototypes

    def count_parameters(self):
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick test
    model = FewShotGNN(input_dim=2000)
    print(f"Few-Shot GNN:")
    print(f"  Total parameters: {model.count_parameters():,}")
    print(f"  Encoder parameters: {model.encoder.count_parameters():,}")

    # Simulate a small graph
    from torch_geometric.data import Data
    n_nodes = 200
    n_edges = 1000
    x = torch.randn(n_nodes, 2000)
    edge_index = torch.randint(0, n_nodes, (2, n_edges))
    data = Data(x=x, edge_index=edge_index)

    # 5-shot 4-way
    support_idx = torch.arange(0, 20)
    support_lab = torch.tensor([0]*5 + [1]*5 + [2]*5 + [3]*5)
    query_idx = torch.arange(20, 60)
    query_lab = torch.randint(0, 4, (40,))

    log_probs, prototypes = model(data, support_idx, support_lab, query_idx, n_classes=4)
    loss, ce, dist = model.compute_loss(log_probs, query_lab, prototypes)

    preds = log_probs.argmax(dim=1)
    acc = (preds == query_lab).float().mean()

    print(f"\n  Forward pass:")
    print(f"    Log-probs: {log_probs.shape}")
    print(f"    Prototypes: {prototypes.shape}")
    print(f"    Loss: {loss.item():.4f}")
    print(f"    Accuracy: {acc.item():.3f}")

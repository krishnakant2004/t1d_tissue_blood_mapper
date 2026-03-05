"""
Graph Attention Network (GAT) Encoder.

3-layer GAT architecture:
  Layer 1: Linear(n_genes → hidden_dim) + BatchNorm + ReLU
  Layer 2: GATConv(hidden_dim, embed_dim, heads=4) + Dropout
  Layer 3: GATConv(embed_dim*4, embed_dim, heads=1)

Output: 128-dimensional embeddings per node + attention weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GATEncoder(nn.Module):
    """
    3-layer Graph Attention Network encoder for cell embedding.

    Processes a cell-cell communication graph and produces 128-dim
    embeddings suitable for prototypical classification.

    Architecture:
        Input (n_genes) → Linear → BN → ReLU
        → GATConv (multi-head attention, 4 heads)
        → GATConv (single-head, final embedding)
        → 128-dim embedding per node

    The attention weights from GATConv reveal which immune cells
    have the strongest influence on each beta cell's representation.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim=256,
        embed_dim=128,
        num_heads=4,
        dropout=0.3,
    ):
        super(GATEncoder, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout

        # Layer 1: Feature compression
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)

        # Layer 2: Graph Attention (multi-head)
        self.gat1 = GATConv(
            in_channels=hidden_dim,
            out_channels=embed_dim,
            heads=num_heads,
            dropout=dropout,
            concat=True,  # Concatenate heads → output dim = embed_dim * num_heads
        )
        self.bn2 = nn.BatchNorm1d(embed_dim * num_heads)

        # Layer 3: Graph Attention (single head, final embedding)
        self.gat2 = GATConv(
            in_channels=embed_dim * num_heads,
            out_channels=embed_dim,
            heads=1,
            dropout=dropout,
            concat=False,  # No concatenation → output dim = embed_dim
        )
        self.bn3 = nn.BatchNorm1d(embed_dim)

        # Dropout
        self.drop = nn.Dropout(dropout)

        # Store attention weights for interpretability
        self._attention_weights_1 = None
        self._attention_weights_2 = None

    def forward(self, x, edge_index, edge_attr=None, return_attention=False):
        """
        Forward pass through the GAT encoder.

        Args:
            x: Node features [n_nodes, input_dim]
            edge_index: Edge indices [2, n_edges]
            edge_attr: Edge weights [n_edges, 1] (optional)
            return_attention: If True, also return attention weights

        Returns:
            embeddings: Node embeddings [n_nodes, embed_dim]
            attention_weights: (optional) Attention scores from GAT layers
        """
        # Layer 1: Feature compression
        h = self.fc1(x)
        h = self.bn1(h)
        h = F.relu(h)
        h = self.drop(h)

        # Layer 2: Multi-head graph attention
        if return_attention:
            h, (edge_index_1, alpha_1) = self.gat1(
                h, edge_index, return_attention_weights=True
            )
            self._attention_weights_1 = (edge_index_1, alpha_1)
        else:
            h = self.gat1(h, edge_index)

        h = self.bn2(h)
        h = F.elu(h)
        h = self.drop(h)

        # Layer 3: Single-head graph attention (final embedding)
        if return_attention:
            h, (edge_index_2, alpha_2) = self.gat2(
                h, edge_index, return_attention_weights=True
            )
            self._attention_weights_2 = (edge_index_2, alpha_2)
        else:
            h = self.gat2(h, edge_index)

        h = self.bn3(h)
        embeddings = F.normalize(h, p=2, dim=1)  # L2 normalize embeddings

        if return_attention:
            attention = {
                "layer1": self._attention_weights_1,
                "layer2": self._attention_weights_2,
            }
            return embeddings, attention

        return embeddings

    def get_attention_weights(self):
        """Return stored attention weights from last forward pass."""
        return {
            "layer1": self._attention_weights_1,
            "layer2": self._attention_weights_2,
        }

    def count_parameters(self):
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick test
    model = GATEncoder(input_dim=2000)
    print(f"GAT Encoder:")
    print(f"  Parameters: {model.count_parameters():,}")
    print(f"  Architecture:\n{model}")

    # Test forward pass
    n_nodes = 100
    x = torch.randn(n_nodes, 2000)
    edge_index = torch.randint(0, n_nodes, (2, 500))

    embeddings, attention = model(x, edge_index, return_attention=True)
    print(f"\n  Input shape:     {x.shape}")
    print(f"  Output shape:    {embeddings.shape}")
    print(f"  Attention keys:  {list(attention.keys())}")

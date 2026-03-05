"""
Prototypical Network for Few-Shot Classification.

Implements the prototypical classification head (Snell et al., 2017):
1. Embed support & query cells using a shared encoder
2. Compute class prototypes = mean of support embeddings per class
3. Classify query cells by nearest Euclidean distance to prototypes
4. Return log-probabilities for cross-entropy loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypicalNetwork(nn.Module):
    """
    Prototypical Network classification head.

    Given embeddings from the GNN encoder, compute class prototypes
    from the support set and classify query samples by distance.

    Mathematical formulation:
        c_k = (1/|S_k|) * Σ_{x_i ∈ S_k} f(x_i)     [class prototype]
        p(y=k|x) = softmax(-||f(x) - c_k||²)          [classification]
    """

    def __init__(self, distance="euclidean", temperature=1.0):
        """
        Args:
            distance: Distance metric ('euclidean' or 'cosine')
            temperature: Temperature scaling for softmax
        """
        super(PrototypicalNetwork, self).__init__()
        self.distance = distance
        self.temperature = temperature

    def compute_prototypes(self, embeddings, labels, n_classes):
        """
        Compute class prototypes from support set embeddings.

        Args:
            embeddings: Support set embeddings [n_support, embed_dim]
            labels: Support set labels [n_support]
            n_classes: Number of classes

        Returns:
            prototypes: Class prototypes [n_classes, embed_dim]
        """
        prototypes = torch.zeros(n_classes, embeddings.shape[1],
                                 device=embeddings.device)

        for c in range(n_classes):
            mask = (labels == c)
            if mask.sum() > 0:
                prototypes[c] = embeddings[mask].mean(dim=0)

        return prototypes

    def compute_distances(self, query_embeddings, prototypes):
        """
        Compute distances from query embeddings to prototypes.

        Args:
            query_embeddings: [n_query, embed_dim]
            prototypes: [n_classes, embed_dim]

        Returns:
            distances: [n_query, n_classes] (negative distances for softmax)
        """
        if self.distance == "euclidean":
            # Euclidean distance: ||q - p||²
            # Expand dimensions for broadcasting
            n_query = query_embeddings.shape[0]
            n_classes = prototypes.shape[0]

            # [n_query, 1, embed_dim] - [1, n_classes, embed_dim]
            diff = query_embeddings.unsqueeze(1) - prototypes.unsqueeze(0)
            distances = torch.sum(diff ** 2, dim=2)  # [n_query, n_classes]

        elif self.distance == "cosine":
            # Cosine similarity → convert to distance
            query_norm = F.normalize(query_embeddings, p=2, dim=1)
            proto_norm = F.normalize(prototypes, p=2, dim=1)
            similarities = torch.mm(query_norm, proto_norm.t())
            distances = 1.0 - similarities

        else:
            raise ValueError(f"Unknown distance: {self.distance}")

        return distances

    def forward(self, support_embeddings, support_labels, query_embeddings, n_classes):
        """
        Prototypical classification.

        Args:
            support_embeddings: [n_support, embed_dim]
            support_labels: [n_support]
            query_embeddings: [n_query, embed_dim]
            n_classes: Number of classes

        Returns:
            log_probs: Log probabilities [n_query, n_classes]
            prototypes: Class prototypes [n_classes, embed_dim]
        """
        # 1. Compute class prototypes from support set
        prototypes = self.compute_prototypes(
            support_embeddings, support_labels, n_classes
        )

        # 2. Compute distances from query to prototypes
        distances = self.compute_distances(query_embeddings, prototypes)

        # 3. Convert to log-probabilities (negative distance → softmax)
        log_probs = F.log_softmax(-distances / self.temperature, dim=1)

        return log_probs, prototypes


class PrototypicalLoss(nn.Module):
    """
    Loss function for Prototypical Networks.

    Combines:
    1. Cross-entropy loss on query predictions
    2. Distance regularization: encourage prototypes to be well-separated
    """

    def __init__(self, lambda_dist=0.1):
        super(PrototypicalLoss, self).__init__()
        self.lambda_dist = lambda_dist
        self.nll_loss = nn.NLLLoss()

    def forward(self, log_probs, query_labels, prototypes):
        """
        Compute total loss.

        Args:
            log_probs: [n_query, n_classes]
            query_labels: [n_query]
            prototypes: [n_classes, embed_dim]

        Returns:
            total_loss, ce_loss, dist_loss
        """
        # Cross-entropy loss
        ce_loss = self.nll_loss(log_probs, query_labels)

        # Distance regularization: penalize close prototypes
        n_classes = prototypes.shape[0]
        dist_loss = torch.tensor(0.0, device=prototypes.device)

        if n_classes > 1:
            for i in range(n_classes):
                for j in range(i + 1, n_classes):
                    d = torch.sum((prototypes[i] - prototypes[j]) ** 2)
                    # Penalize if prototypes are too close
                    dist_loss += torch.exp(-d)

            dist_loss = dist_loss / (n_classes * (n_classes - 1) / 2)

        total_loss = ce_loss + self.lambda_dist * dist_loss

        return total_loss, ce_loss, dist_loss


if __name__ == "__main__":
    # Quick test
    proto_net = PrototypicalNetwork(distance="euclidean")
    loss_fn = PrototypicalLoss()

    # Simulate: 20 support (5-shot × 4 classes), 40 query
    n_support = 20
    n_query = 40
    embed_dim = 128
    n_classes = 4

    support_emb = torch.randn(n_support, embed_dim)
    support_lab = torch.tensor([0]*5 + [1]*5 + [2]*5 + [3]*5)
    query_emb = torch.randn(n_query, embed_dim)
    query_lab = torch.randint(0, n_classes, (n_query,))

    log_probs, prototypes = proto_net(support_emb, support_lab, query_emb, n_classes)
    total_loss, ce_loss, dist_loss = loss_fn(log_probs, query_lab, prototypes)

    predictions = log_probs.argmax(dim=1)
    accuracy = (predictions == query_lab).float().mean()

    print(f"Prototypical Network Test:")
    print(f"  Support: {n_support}, Query: {n_query}")
    print(f"  Log-probs shape: {log_probs.shape}")
    print(f"  Prototypes shape: {prototypes.shape}")
    print(f"  Total loss: {total_loss.item():.4f}")
    print(f"  CE loss: {ce_loss.item():.4f}")
    print(f"  Dist loss: {dist_loss.item():.4f}")
    print(f"  Accuracy: {accuracy.item():.3f}")

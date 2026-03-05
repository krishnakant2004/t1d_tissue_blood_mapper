"""
Episode Sampler for Few-Shot Learning.

Generates episodes (support + query sets) for episodic training.
Each episode samples K examples per class for the support set
and Q examples per class for the query set.
"""

import numpy as np
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import K_SHOT, N_QUERY, N_WAY, SEED

np.random.seed(SEED)


class EpisodeSampler:
    """
    Samples few-shot episodes from the dataset.

    Each episode consists of:
    - Support set: K examples per class (for computing prototypes)
    - Query set: Q examples per class (for evaluation/loss)

    The support and query sets are disjoint within each episode.
    """

    def __init__(self, labels, n_way=N_WAY, k_shot=K_SHOT, n_query=N_QUERY):
        """
        Args:
            labels: Array of class labels for all beta cells
            n_way: Number of classes per episode
            k_shot: Number of support examples per class
            n_query: Number of query examples per class
        """
        self.labels = np.array(labels)
        self.n_way = n_way
        self.k_shot = k_shot
        self.n_query = n_query

        # Index samples by class
        self.class_indices = {}
        unique_classes = np.unique(self.labels)

        for c in unique_classes:
            self.class_indices[c] = np.where(self.labels == c)[0]

        # Verify sufficient samples
        self.available_classes = []
        for c, indices in self.class_indices.items():
            if len(indices) >= k_shot + 1:  # At least k_shot + 1 query
                self.available_classes.append(c)

        if len(self.available_classes) < n_way:
            print(f"  WARNING: Only {len(self.available_classes)} classes have "
                  f"enough samples (need {n_way}). Adjusting n_way.")
            self.n_way = len(self.available_classes)

        print(f"  Episode Sampler initialized:")
        print(f"    Classes: {self.n_way}-way")
        print(f"    Support: {self.k_shot}-shot")
        print(f"    Query: {self.n_query} per class")
        for c in self.available_classes:
            print(f"    Class {c}: {len(self.class_indices[c])} samples")

    def sample_episode(self):
        """
        Sample one episode (support + query sets).

        Returns:
            support_indices: Indices into the labels array [n_way * k_shot]
            support_labels: Labels for support set [n_way * k_shot]
            query_indices: Indices into the labels array [n_way * n_query]
            query_labels: Labels for query set [n_way * n_query]
        """
        # Select classes for this episode
        episode_classes = np.random.choice(
            self.available_classes, self.n_way, replace=False
        )

        support_indices = []
        support_labels = []
        query_indices = []
        query_labels = []

        for new_label, original_class in enumerate(episode_classes):
            class_samples = self.class_indices[original_class].copy()
            np.random.shuffle(class_samples)

            # Split into support and query
            n_available = len(class_samples)
            n_query_actual = min(self.n_query, n_available - self.k_shot)
            n_query_actual = max(1, n_query_actual)

            support = class_samples[:self.k_shot]
            query = class_samples[self.k_shot:self.k_shot + n_query_actual]

            support_indices.extend(support)
            support_labels.extend([new_label] * len(support))
            query_indices.extend(query)
            query_labels.extend([new_label] * len(query))

        return (
            np.array(support_indices),
            np.array(support_labels),
            np.array(query_indices),
            np.array(query_labels),
        )

    def sample_episodes(self, n_episodes):
        """Generate multiple episodes."""
        episodes = []
        for _ in range(n_episodes):
            episodes.append(self.sample_episode())
        return episodes


class GraphEpisodeSampler(EpisodeSampler):
    """
    Episode sampler adapted for graph-based few-shot learning.

    Maps beta cell indices (in the label array) to their positions
    in the graph node list (offset by n_immune).
    """

    def __init__(self, labels, beta_node_indices, **kwargs):
        """
        Args:
            labels: Array of class labels for beta cells
            beta_node_indices: Indices of beta cells in the graph
                              (e.g., torch.arange(n_immune, n_immune + n_beta))
            **kwargs: Additional args for EpisodeSampler
        """
        super().__init__(labels, **kwargs)
        self.beta_node_indices = np.array(beta_node_indices)

    def sample_graph_episode(self):
        """
        Sample an episode with graph-level indices.

        Returns indices that can be directly used to index into
        the graph's node embeddings.
        """
        support_idx, support_lab, query_idx, query_lab = self.sample_episode()

        # Map to graph node indices
        support_graph_idx = self.beta_node_indices[support_idx]
        query_graph_idx = self.beta_node_indices[query_idx]

        return (
            torch.tensor(support_graph_idx, dtype=torch.long),
            torch.tensor(support_lab, dtype=torch.long),
            torch.tensor(query_graph_idx, dtype=torch.long),
            torch.tensor(query_lab, dtype=torch.long),
        )


if __name__ == "__main__":
    # Test
    labels = np.array([0]*30 + [1]*30 + [2]*20 + [3]*20)
    sampler = EpisodeSampler(labels, n_way=4, k_shot=5, n_query=10)

    s_idx, s_lab, q_idx, q_lab = sampler.sample_episode()
    print(f"\nEpisode:")
    print(f"  Support: {len(s_idx)} samples, labels: {np.bincount(s_lab)}")
    print(f"  Query:   {len(q_idx)} samples, labels: {np.bincount(q_lab)}")

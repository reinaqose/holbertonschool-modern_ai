#!/usr/bin/env python3
"""Evaluate the optimal number of clusters for K-Means."""

from sklearn import metrics

K_Means = __import__('2-k_means').K_Means


def optimal_k(X, max_clusters, random_state):
    """Evaluate K-Means using inertia and silhouette scores.

    Args:
        X (numpy.ndarray): Input data.
        max_clusters (int): Maximum number of clusters to evaluate.
        random_state (int): Random seed for reproducibility.

    Returns:
        tuple:
            ks (list[int]): Evaluated cluster numbers.
            inertia_values (list[float]): Inertia values for each k.
            silhouette_values (list[float]): Silhouette scores for each k.
    """
    ks = []
    inertia_values = []
    silhouette_values = []

    for k in range(2, max_clusters + 1):
        model = K_Means(X, n_clusters=k, random_state=random_state)

        ks.append(k)
        inertia_values.append(model.inertia_)
        silhouette_values.append(
            metrics.silhouette_score(X, model.labels_)
        )

    return ks, inertia_values, silhouette_values

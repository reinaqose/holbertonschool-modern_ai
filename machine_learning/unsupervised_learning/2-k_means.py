#!/usr/bin/env python3
"""Module for K-Means clustering of tabular data."""

from sklearn import cluster


def K_Means(X, n_clusters, random_state):
    """Return a K-Means model fitted to the input data.

    Args:
        X: Tabular data with shape (n_samples, n_features).
        n_clusters: Number of clusters to find.
        random_state: Random seed for reproducibility.
    """
    model = cluster.KMeans(
        n_clusters=n_clusters, random_state=random_state
    )
    return model.fit(X)

#!/usr/bin/env python3
"""Agglomerative Hierarchical Clustering module."""

from sklearn import cluster
from sklearn import metrics

Apply_PCA = __import__('1-pca').Apply_PCA


def Agglomerative_Clustering(X, n_clusters, random_state,
                             n_components, use_pca_data=True):
    """Perform Agglomerative Hierarchical Clustering using Ward linkage.

    Args:
        X (numpy.ndarray): Input data.
        n_clusters (int): Number of clusters.
        random_state (int): Random seed for reproducibility.
        n_components (int): Number of PCA components.
        use_pca_data (bool): Whether to apply PCA before clustering.

    Returns:
        tuple:
            model: Fitted Agglomerative Clustering model.
            X_used (numpy.ndarray): Data used for clustering.
            score (float or None): Silhouette score, or None
                if n_clusters is 1.
    """
    if use_pca_data:
        X_used, _ = Apply_PCA(X, n_components, random_state)
    else:
        X_used = X

    model = cluster.AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage='ward'
    )

    model.fit(X_used)

    score = None

    if n_clusters > 1:
        score = metrics.silhouette_score(X_used, model.labels_)

    return model, X_used, score

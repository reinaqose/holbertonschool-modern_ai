#!/usr/bin/env python3
"""Module for dimensionality reduction with principal component analysis."""

from sklearn import decomposition


def Apply_PCA(X, n_components, random_state):
    """Return PCA-transformed data and the fitted PCA instance.

    Args:
        X: Tabular data with shape (n_samples, n_features).
        n_components: Component count, variance fraction, or None for all.
        random_state: Random seed for reproducibility.
    """
    pca = decomposition.PCA(
        n_components=n_components, random_state=random_state
    )
    return pca.fit_transform(X), pca

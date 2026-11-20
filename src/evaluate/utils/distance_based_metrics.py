"""
distance_based_metrics.py: handles evaluation metrics for distance. 
Provides Euclidean distance, average cosine similarity, and mean dynamic time warping distance.
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array

from .utils import _kur, _skew


def ed(X: Array, X_syn: Array) -> Array:
    """Calculate the mean Euclidean distance between real and synthetic series.

    Args:
        X: Real time-series data.
        X_syn: Synthetic time-series data.

    Returns:
        Mean Euclidean distance between real and synthetic data.
    """
    return jnp.linalg.norm(X - X_syn, axis=1).mean()


def _ts_features(x: Array):
    """Extract statistical features from a multivariate time series."""
    # (skew, kurt) = _skew(x), _kur(x)

    return jnp.concatenate(
        [
            jnp.median(x, 1),
            jnp.mean(x, 1),
            jnp.std(x, 1),
            jnp.var(x, 1),
            jnp.sqrt(jnp.mean(x**2, 1)),
            jnp.min(x, 1),
            jnp.max(x, 1),
        ],
        axis=-1,
    )


def acs(X: Array, X_syn: Array):
    """Calculates mean cosine similarity across all real-synthetic series pairs."""
    real = _ts_features(X)
    synthetic = _ts_features(X_syn)

    real_unit = real / jnp.maximum(jnp.linalg.norm(real, axis=1, keepdims=True), 1e-8)
    synthetic_unit = synthetic / jnp.maximum(jnp.linalg.norm(synthetic, axis=1, keepdims=True), 1e-8)

    return jnp.dot(real_unit.mean(axis=0), synthetic_unit.mean(axis=0))


def dtw(X, X_syn):
    """Calculates mean dynamic time warping distance."""
    def _dtw(s1: Array, s2: Array, window=None, penalty=0.0):
        s1 = s1.reshape(s1.shape[0], -1)
        s2 = s2.reshape(s2.shape[0], -1)
        r, c = s1.shape[0], s2.shape[0]
        w = max(r, c) if window is None else window
        cost = jnp.sum((s1[:, None, :] - s2[None, :, :]) ** 2, axis=-1)

        i = jnp.arange(r)[:, None]
        j = jnp.arange(c)[None, :]

        band = (j >= i - max(0, r - c) - w + 1) & (j < i + max(0, c - r) + w)
        cost = jnp.where(band, cost, jnp.inf)

        def row(prev, d):
            def cell(left, x):
                diag, up, dij = x
                val = dij + jnp.minimum(diag, jnp.minimum(up, left) + penalty)
                return val, val

            _, new = jax.lax.scan(cell, jnp.inf, (prev[:-1], prev[1:], d))
            return jnp.concatenate([jnp.full((1,), jnp.inf), new]), None

        init = jnp.full((c + 1,), jnp.inf).at[0].set(0.0)
        last, _ = jax.lax.scan(row, init, cost)
        return jnp.sqrt(last[-1])

    distance_dtw = jax.vmap(_dtw, in_axes=(0, 0))(X, X_syn)
    return distance_dtw.mean()

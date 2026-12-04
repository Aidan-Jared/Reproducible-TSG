"""Distance-based evaluation metrics for comparing real and synthetic time-series datasets.

Implements pairwise Euclidean distance (`ed`), summary-feature average cosine similarity
(`acs`), and dynamic programming Dynamic Time Warping distance (`dtw`) in JAX.
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array

from .utils import _kur, _skew


def ed(X: Array, X_syn: Array) -> Array:
    """Calculates the mean temporal Euclidean distance between paired real and synthetic series.

    Args:
        X: Real time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic time-series dataset of shape `(num_samples, seq_len, feat_dim)`.

    Returns:
        Scalar mean L2 norm along the temporal axis across samples and features.
    """
    return jnp.linalg.norm(X - X_syn, axis=1).mean()


def _ts_features(x: Array) -> Array:
    """Extracts per-sample temporal summary statistics concatenated across channels.

    Computes median, mean, standard deviation, variance, RMS, minimum, and maximum
    along the temporal axis (`axis=1`) and flattens across features.

    Args:
        x: Time-series batch of shape `(num_samples, seq_len, feat_dim)`.

    Returns:
        Feature matrix of shape `(num_samples, 7 * feat_dim)`.
    """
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


def acs(X: Array, X_syn: Array) -> Array:
    """Calculates the average cosine similarity between real and synthetic summary feature vectors.

    Normalizes per-sample summary vectors (`_ts_features`) to unit L2 norm and computes the
    dot product of their dataset-level means (equivalent to the mean pairwise cosine similarity).

    Args:
        X: Real time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic time-series dataset of shape `(num_samples, seq_len, feat_dim)`.

    Returns:
        Scalar average cosine similarity in `[-1.0, 1.0]`.
    """
    real = _ts_features(X)
    synthetic = _ts_features(X_syn)

    real_unit = real / jnp.maximum(jnp.linalg.norm(real, axis=1, keepdims=True), 1e-8)
    synthetic_unit = synthetic / jnp.maximum(
        jnp.linalg.norm(synthetic, axis=1, keepdims=True), 1e-8
    )

    return jnp.dot(real_unit.mean(axis=0), synthetic_unit.mean(axis=0))


def dtw(X: Array, X_syn: Array) -> Array:
    """Calculates the mean Dynamic Time Warping (DTW) distance between paired sequences.

    Vectorizes a JAX `lax.scan` dynamic programming solver with optional Sakoe-Chiba
    band constraints over aligned pairs `(X[i], X_syn[i])`.

    Args:
        X: Real time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic time-series dataset of shape `(num_samples, seq_len, feat_dim)`.

    Returns:
        Scalar mean DTW distance across all sample pairs.
    """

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

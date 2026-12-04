"""Statistical moment helper utilities for time-series evaluation metrics."""

import jax.numpy as jnp
from jax import jit
from jaxtyping import Array


@jit
def _center(x: Array) -> Array:
    """Centers each feature channel by subtracting its global mean across samples and time.

    Args:
        x: Time-series dataset of shape `(num_samples, seq_len, feat_dim)`.

    Returns:
        Zero-mean centered array of shape `(num_samples, seq_len, feat_dim)`.
    """
    return x - x.mean((0, 1), keepdims=True)


@jit
def _skew(x: Array) -> Array:
    """Calculates the sample skewness of each feature across samples and time steps.

    Args:
        x: Time-series dataset of shape `(num_samples, seq_len, feat_dim)`.

    Returns:
        1D array of per-feature skewness values of shape `(feat_dim,)`.
    """
    x = _center(x)
    x3 = jnp.pow(x, 3).mean((0, 1), keepdims=True)
    x3_std = jnp.pow(x.std((0, 1), keepdims=True), 3)
    return (x3 / x3_std)[0, 0]


@jit
def _kur(x: Array) -> Array:
    """Calculates the excess kurtosis ($\\mu_4 / \\sigma^4 - 3$) of each feature across samples and time.

    Args:
        x: Time-series dataset of shape `(num_samples, seq_len, feat_dim)`.

    Returns:
        1D array of per-feature excess kurtosis values of shape `(feat_dim,)`.
    """
    x = _center(x)
    x4 = jnp.pow(x, 4).mean((0, 1), keepdims=True)
    x4_std = jnp.pow(x.var((0, 1), keepdims=True), 2)
    return ((x4 / x4_std) - 3)[0, 0]

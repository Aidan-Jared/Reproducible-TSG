"""
utils.py: Utility functions for centering time-series data and calculating skewness and excess kurtosis.
"""

from jax import jit
import jax.numpy as jnp


@jit
def _center(x):
    """Centre each feature by subtracting its mean.
    
    Args:
        x: time-series data with shape.
    """
    return x - x.mean((0, 1), keepdims=True)


@jit
def _skew(x):
    """Calculate the skewness of each feature."""
    x = _center(x)
    x3 = jnp.pow(x, 3).mean((0, 1), keepdims=True)
    x3_std = jnp.pow(x.std((0, 1), keepdims=True), 3)
    return (x3 / x3_std)[0, 0]


@jit
def _kur(x):
    """Calculate the excess kurtosis of each feature."""
    x = _center(x)
    x4 = jnp.pow(x, 4).mean((0, 1), keepdims=True)
    x4_std = jnp.pow(x.var((0, 1), keepdims=True), 2)
    return ((x4 / x4_std) - 3)[0, 0]

"""
feature_based_metrics.py: Provides autocorrelation, marginal distribution (histogram), autocorrelation
function, skewness and kurtosis comparisons between real data X and synthetic data X_syn.
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array

from .utils import _center, _kur, _skew


def _bit_length(x: int):
    """Calculate bit length of a non-negative integer.

    Args:
        x: integer value.

    Returns:
        Bit length of the absolute value of x.
    """
    x = jnp.asarray(x)
    nbits = jnp.iinfo(jnp.dtype(x)).bits
    return nbits - jax.lax.clz(jnp.abs(x))


def autocorrelation(X: Array, X_syn: Array, max_lag: int = 4) -> Array:
    """Compare the autocorrelation of real and synthetic data.
 
    Args:
        X: Real data.
        X_syn: Synthetic data.
        max_lag: Largest lag to include (starting at lag 0 and capped at the sequence length).
 
    Returns:
        Mean squared difference between the real and synthetic autocorrelations across the
        included lags and features.
    """
    max_lag = min(max_lag, X.shape[1])

    def _auto(x: Array):
        x = x - x.mean(axis=1, keepdims=True)
        n_fft = 1 << _bit_length(2 * x.shape[1] - 1)
        F = jnp.fft.rfft(x, n=n_fft, axis=1)
        acov = jnp.fft.irfft(F * jnp.conj(F), n=n_fft, axis=1)[:, : max_lag + 1, :]
        lag_zero = acov[:, :1, :]
        valid = lag_zero > 0
        normalized = acov / jnp.where(valid, lag_zero, 1.0)
        return jnp.where(valid, normalized, 0.0).mean(0)

    real_ac = _auto(X)
    syn_ac = _auto(X_syn)

    return jnp.mean((real_ac - syn_ac) ** 2)


def _histoLoss(
    X: Array,
    X_syn: Array,
    n_bins: int = 50,
) -> Array:
    """Compare the marginal distributions of real and synthetic data using histogram densities.
    
    Args:
        n_bins: number of histogram bins.

    Returns: 
        Mean absolute difference between the histogram densities.
    """
    def _hist(x, n_bins, bins=None):
        if bins is None:
            a = x.min()
            b = x.max()
            b = jax.lax.cond(a == b, lambda b: b + 1e-5, lambda b: b, x.max())
            count, bins = jnp.histogram(x, bins=n_bins, range=(a, b))
        else:
            count, _ = jnp.histogram(x, bins=bins)

        delta = bins[1] - bins[0]
        count = count / delta / (x.shape[0] * x.shape[1])
        return count, bins

    _hist_jit = jax.jit(_hist, static_argnames="n_bins")
    densities = []
    edges = []

    for i in range(X.shape[2]):
        temp_den = []
        temp_edges = []
        for j in range(X.shape[1]):
            x_ji = X[:, j, i].reshape(-1, 1)
            d, b = _hist_jit(x_ji, n_bins)
            temp_den.append(d)
            temp_edges.append(b)
        densities.append(temp_den)
        edges.append(temp_edges)

    loss = []

    for i in range(X_syn.shape[2]):
        for j in range(X_syn.shape[1]):
            x_ji = X_syn[:, j, i].reshape(-1, 1) # edited from 'X' to 'X_syn' here
            den, _ = _hist_jit(x_ji, n_bins, bins=edges[i][j])
            loss.append(jnp.abs(den - densities[i][j]).mean(0))
    return jnp.stack(loss).mean()


def mdd(X: Array, X_syn: Array, n_bins: int = 50) -> Array:
    """Marginal distribution difference between real and synthetic data using histogram densities.
    
    Returns:
        Mean absolute difference between the real and synthetic marginal histogram densities.
    """
    return _histoLoss(X, X_syn, n_bins=n_bins)


def acd(X: Array, X_syn: Array, max_lag: int = 64) -> Array:
    """Autocorrelation difference between real and synthetic data.

    Args:
        max_lag: Number of lags to include, starting at lag 0 (capped at the sequence length).

    Returns:
        Mean of the synthetic minus real autocorrelation values across the included lags and features.
    """
    def _acf(x: Array, max_lag: int):
        x = _center(x)
        std = jnp.var(x, axis=(0, 1))

        acf = []

        max_lag = min(max_lag, x.shape[1])

        for i in range(max_lag):
            if i > 0:
                y = x[:, i:] * x[:, :-i]
            else:
                y = jnp.pow(x, 2)

            acf.append(jnp.mean(y, (0, 1)) / std)
        return jnp.stack(acf)


    acf_real = _acf(X, max_lag)
    acf_syn = _acf(X_syn, max_lag)

    return jnp.mean(acf_syn - acf_real)


def sd(X, X_syn) -> Array:
    """Skewness difference between real and synthetic data."""
    skew_real = _skew(X)
    skew_syn = _skew(X_syn)
    return jnp.mean(jnp.abs(skew_syn - skew_real))


def kd(X: Array, X_syn: Array) -> Array:
    """Kurtosis difference between real and synthetic data."""
    kur_real = _kur(X)
    kur_syn = _kur(X_syn)
    return jnp.mean(jnp.abs(kur_syn - kur_real))

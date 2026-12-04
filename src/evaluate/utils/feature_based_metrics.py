"""Feature-based statistical and temporal fidelity metrics for synthetic time series.

Provides FFT-based autocorrelation MSE (`autocorrelation`), marginal histogram density
difference (`mdd`), signed autocorrelation difference (`acd`), skewness difference (`sd`),
and excess kurtosis difference (`kd`).
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array

from .utils import _center, _kur, _skew


def _bit_length(x: int) -> Array:
    """Calculates the bit length of the absolute value of an integer.

    Args:
        x: Integer input value.

    Returns:
        Scalar integer array representing `floor(log2(|x|)) + 1` (or `0` if `x == 0`).
    """
    x = jnp.asarray(x)  # ty: ignore[invalid-assignment]
    nbits = jnp.iinfo(jnp.dtype(x)).bits  # ty: ignore[no-matching-overload]
    return nbits - jax.lax.clz(jnp.abs(x))


def autocorrelation(X: Array, X_syn: Array, max_lag: int = 4) -> Array:
    """Compares sample-level normalized autocorrelation functions via mean squared error.

    Computes per-sequence normalized autocovariances up to `max_lag` using zero-padded
    rFFT convolution and averages across samples before taking the MSE.

    Args:
        X: Real time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        max_lag: Maximum lag index included (inclusive, capped at `seq_len`).

    Returns:
        Scalar mean squared difference between real and synthetic autocorrelation curves.
    """
    max_lag = min(max_lag, X.shape[1])

    def _auto(x: Array):
        x = x - x.mean(axis=1, keepdims=True)
        n_fft = 1 << _bit_length(2 * x.shape[1] - 1)
        F = jnp.fft.rfft(x, n=n_fft, axis=1)  # ty: ignore[invalid-argument-type]
        acov = jnp.fft.irfft(F * jnp.conj(F), n=n_fft, axis=1)[:, : max_lag + 1, :]  # ty: ignore[invalid-argument-type]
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
    """Computes the mean absolute difference between per-timestep, per-channel histogram densities.

    Fits bin edges on `X[:, t, c]` for every `(t, c)` pair and evaluates empirical probability
    densities on both `X` and `X_syn`.

    Args:
        X: Real time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        n_bins: Number of equal-width histogram bins per marginal distribution.

    Returns:
        Scalar mean L1 distance between real and synthetic marginal densities.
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
            x_ji = X_syn[:, j, i].reshape(-1, 1)  # edited from 'X' to 'X_syn' here
            den, _ = _hist_jit(x_ji, n_bins, bins=edges[i][j])
            loss.append(jnp.abs(den - densities[i][j]).mean(0))
    return jnp.stack(loss).mean()


def mdd(X: Array, X_syn: Array, n_bins: int = 50) -> Array:
    """Calculates the Marginal Distribution Difference (MDD) via histogram density L1 error.

    Args:
        X: Real time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        n_bins: Number of histogram bins used for density estimation.

    Returns:
        Scalar mean absolute difference between real and synthetic marginal histogram densities.
    """
    return _histoLoss(X, X_syn, n_bins=n_bins)


def acd(X: Array, X_syn: Array, max_lag: int = 64) -> Array:
    """Calculates the signed Autocorrelation Difference (ACD) between synthetic and real datasets.

    Computes dataset-centered cross-lag covariances normalized by feature variance for lags
    `0` through `min(max_lag, seq_len) - 1` and returns the mean signed difference.

    Args:
        X: Real time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        max_lag: Number of lags to compute starting from lag 0 (capped at `seq_len`).

    Returns:
        Scalar mean difference `mean(acf_syn - acf_real)` across lags and features.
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


def sd(X: Array, X_syn: Array) -> Array:
    """Calculates the mean absolute Skewness Difference (SD) across features.

    Args:
        X: Real time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic time-series dataset of shape `(num_samples, seq_len, feat_dim)`.

    Returns:
        Scalar mean L1 error between per-feature skewness values.
    """
    skew_real = _skew(X)
    skew_syn = _skew(X_syn)
    return jnp.mean(jnp.abs(skew_syn - skew_real))


def kd(X: Array, X_syn: Array) -> Array:
    """Calculates the mean absolute excess Kurtosis Difference (KD) across features.

    Args:
        X: Real time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic time-series dataset of shape `(num_samples, seq_len, feat_dim)`.

    Returns:
        Scalar mean L1 error between per-feature excess kurtosis values.
    """
    kur_real = _kur(X)
    kur_syn = _kur(X_syn)
    return jnp.mean(jnp.abs(kur_syn - kur_real))

"""Parametric time-series perturbation and pseudo-generator transformations in JAX.

Implements controlled distribution-modulating transformations parameterized by intensity
$k \\in [0, 1]$ (including copy/subset shuffling, record and segment mixing, channel and
temporal block shuffling, Gaussian and salt-and-pepper noise, circular misalignment,
moving-average smoothing, STL decomposition/recombination, and discrete wavelet
attenuation) for benchmarking synthetic time-series evaluation measures.

Based on the paper:
    Michael Stenger, Robert Leppich, André Bauer, and Samuel Kounev,
    "STEB: In Search of the Best Evaluation Approach for Synthetic Time Series,"
    arXiv:2505.21160, 2025.
    arXiv: https://arxiv.org/abs/2505.21160
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import jaxwavelets as wt
import numpy as np
from jaxtyping import Array, PRNGKeyArray
from joblib import Parallel, delayed
from statsmodels.tsa.seasonal import STL


def just_copy_shuffle(
    X: Array, k: float, replace: bool = False, *, key: PRNGKeyArray
) -> Array:
    """Copies and shuffles a fraction `k` of leading records, optionally with replacement.

    Args:
        X: Input dataset array of shape `(num_samples, seq_len, feat_dim)`.
        k: Fraction of records in `[0.0, 1.0]` to resample/shuffle. If `0.0`, returns `X`.
        replace: Whether to sample indices with replacement.
        key: JAX PRNG key for index sampling.

    Returns:
        Perturbed dataset array of shape `(num_samples, seq_len, feat_dim)`.
    """
    if k == 1.0:
        idx = jr.choice(key, X.shape[0], shape=(X.shape[0],), replace=replace)
        return X[idx]
    if k == 0.0:
        return X

    subset = jnp.ceil(X.shape[0] * k).astype(jnp.int32)
    shuffle = X[:subset]
    unchanged = X[subset:]
    idx = jr.choice(key, subset, shape=(shuffle.shape[0],), replace=replace)
    return jnp.concatenate([shuffle[idx], unchanged])


def subset_copy(X: Array, k: float, *, key: PRNGKeyArray) -> Array:
    """Retains a random subset of size `int(N * k)` and fills remaining rows by resampling from it.

    Models mode collapse or reduced sample diversity while preserving real training records.

    Args:
        X: Input dataset array of shape `(num_samples, seq_len, feat_dim)`.
        k: Fraction of unique records to retain in `[0.0, 1.0]`. If `0.0`, returns `X`.
        key: JAX PRNG key for subset selection, resampling, and final row permutation.

    Returns:
        Resampled dataset array of shape `(num_samples, seq_len, feat_dim)`.
    """
    if k == 0.0:
        return X
    if k == 1.0:
        return X[jr.permutation(key, X.shape[0])]
    subset = int(X.shape[0] * k)

    (k1, k2, k3) = jax.random.split(key, 3)

    retained = jr.permutation(k1, X.shape[0])[:subset]
    shuffle = jr.choice(k2, retained, shape=(X.shape[0] - subset,))

    idx = jnp.concatenate(
        [retained, shuffle],
    )

    return X[jr.permutation(k3, idx)]


def copy_mixture(X: Array, X_syn: Array, k: float, *, key: PRNGKeyArray) -> Array:
    """Replaces a random fraction `k` of synthetic records in `X_syn` with real records from `X`.

    Args:
        X: Real dataset array of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic dataset array of shape `(num_samples, seq_len, feat_dim)`.
        k: Proportion of synthetic rows in `[0.0, 1.0]` overwritten with real donor rows.
        key: JAX PRNG key for selecting target and donor row indices.

    Returns:
        Mixed dataset array of shape `(num_samples, seq_len, feat_dim)`.
    """
    if k == 0.0:
        return X_syn
    if k == 1.0:
        return X

    subset = int(X.shape[0] * k)

    k1, k2 = jr.split(key)

    rows = jr.permutation(k1, X.shape[0])[:subset]
    donors = jr.permutation(k2, X.shape[0])[:subset]

    return X_syn.at[rows].set(X[donors])


def segment_copy(X: Array, X_syn: Array, k: float, *, key: PRNGKeyArray) -> Array:
    """Splices contiguous temporal segments from real records `X` into synthetic records `X_syn`.

    For each sequence, copies random contiguous windows of length `round(seq_len * k / 2)`
    until a total temporal budget of `round(seq_len * k)` steps is replaced.

    Args:
        X: Real dataset array of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic dataset array of shape `(num_samples, seq_len, feat_dim)`.
        k: Fraction of sequence length in `[0.0, 1.0]` to overwrite with real segments.
        key: JAX PRNG key split across sequences for block target/donor/source sampling.

    Returns:
        Dataset array of shape `(num_samples, seq_len, feat_dim)` with spliced real segments.
    """
    if k == 0.0:
        return X_syn
    if k == 1.0:
        return X

    n, length, C = X.shape

    budget = max(1, round(length * k))
    block = max(1, round(length * k / 2))

    starts = jnp.arange(0, length, block)
    n_blocks = starts.shape[0]
    offs = jnp.arange(block)

    def _swap(x_syn, key, train):
        k1, k2, k3 = jr.split(key, 3)
        targets = jr.permutation(k1, starts)
        donors = jr.randint(k2, (n_blocks,), 0, n)
        sources = jr.randint(k3, (n_blocks,), 0, length - block + 1)

        w = jnp.minimum(length - targets, block)
        c = jnp.minimum(jnp.cumsum(w), budget)
        a = c - jnp.concatenate([jnp.zeros(1, c.dtype), c[:-1]])

        vals = train[donors[:, None], sources[:, None] + offs]
        mask = offs < a[:, None]
        dst = jnp.where(mask, targets[:, None] + offs, length)

        return x_syn.at[dst.ravel()].set(vals.reshape(-1, C), mode="drop")

    keys = jr.split(key, n)

    return jax.vmap(_swap, in_axes=(0, 0, None))(X_syn, keys, X)


def channel_shuffle(X: Array, k: float, *, key: PRNGKeyArray) -> Array:
    """Independently permutes each feature channel across a random subset of `int(N * k)` records.

    Breaks cross-channel correlations while preserving per-channel marginal distributions.

    Args:
        X: Input dataset array of shape `(num_samples, seq_len, feat_dim)`.
        k: Fraction of records in `[0.0, 1.0]` whose channels are shuffled across samples.
        key: JAX PRNG key for row selection and per-channel permutations.

    Returns:
        Channel-shuffled dataset array of shape `(num_samples, seq_len, feat_dim)`.

    Raises:
        ValueError: If `X` has fewer than 2 feature channels (`X.shape[2] < 2`).
    """
    if k == 0.0:
        return X
    if X.shape[2] < 2:
        raise ValueError("ChannelShuffle requires at least two channels.")
    subset = int(X.shape[0] * k)
    subkey, key = jax.random.split(key)
    rows = jr.permutation(subkey, X.shape[0])[:subset]

    def _swap(x, key):
        idx = jr.permutation(key, rows)
        return x.at[rows].set(x[idx])

    keys = jr.split(key, X.shape[2])
    return jax.vmap(_swap, in_axes=(2, 0), out_axes=2)(X, keys)


def time_shuffle(
    X: Array, k: float, block_size: int = 1, *, key: PRNGKeyArray
) -> Array:
    """Randomly permutes contiguous temporal blocks within a fraction `k` of sequences.

    Disrupts temporal ordering and autocorrelation while preserving value distributions.

    Args:
        X: Input dataset array of shape `(num_samples, seq_len, feat_dim)`.
        k: Fraction of records in `[0.0, 1.0]` to apply temporal block shuffling to.
        block_size: Length of each contiguous temporal block to permute (defaults to `1`).
        key: JAX PRNG key for selecting records and block permutations.

    Returns:
        Time-shuffled dataset array of shape `(num_samples, seq_len, feat_dim)`.

    Raises:
        ValueError: If `block_size < 1` or `block_size >= seq_len`.
    """
    if k == 0.0:
        return X
    n, l, _ = X.shape
    if block_size < 1:
        raise ValueError("block_size must be positive")
    if block_size >= l:
        raise ValueError("TimeShuffle requires at least two time blocks.")

    n_blocks = l // block_size

    starts = jnp.arange(n_blocks) * block_size

    lens = jnp.minimum(block_size, l - starts)

    subset = int(X.shape[0] * k)

    k1, k2 = jr.split(key)

    sel = jnp.zeros(n, jnp.bool).at[jr.permutation(k1, n)[:subset]].set(True)

    t = jnp.arange(l)

    def _order(key):
        perm = jr.permutation(key, n_blocks)

        pl = lens[perm]
        ends = jnp.cumsum(pl)
        offsets = ends - pl
        j = jnp.searchsorted(ends, t, side="right")

        return starts[perm[j]] + (t - offsets[j])

    orders = jax.vmap(_order)(jr.split(k2, n))
    shuffled = jnp.take_along_axis(X, orders[..., None], axis=1)

    return jnp.where(sel[:, None, None], shuffled, X)


def gaussian_noise(X: Array, k: float, *, key: PRNGKeyArray) -> Array:
    """Adds zero-mean i.i.d. Gaussian noise scaled by $\\sqrt{k / 2}$ to `X`.

    Args:
        X: Input dataset array of shape `(num_samples, seq_len, feat_dim)`.
        k: Noise intensity parameter controlling variance `k / 2`.
        key: JAX PRNG key for sampling standard normal noise.

    Returns:
        Noisy dataset array of shape `(num_samples, seq_len, feat_dim)`.
    """
    noise = jnp.sqrt(k / 2) * jr.normal(key, shape=X.shape, dtype=X.dtype)
    return X + noise


def misalignment(X: Array, k: float, *, key: PRNGKeyArray) -> Array:
    """Applies random circular temporal shifts per channel with boundary smoothing.

    Each `(sample, channel)` series is shifted with probability `k` by a random offset
    in `[-int(k * (seq_len - 1)), int(k * (seq_len - 1))]`, and the wrap-around seam
    is smoothed by averaging adjacent boundary points.

    Args:
        X: Input dataset array of shape `(num_samples, seq_len, feat_dim)`.
        k: Intensity parameter in `[0.0, 1.0]` controlling shift probability and max offset.
        key: JAX PRNG key for Bernoulli masks, shift magnitudes, and directions.

    Returns:
        Temporally misaligned dataset array of shape `(num_samples, seq_len, feat_dim)`.
    """
    assert X.ndim > 1

    batch, length, channels = X.shape
    max_shift = int(k * (length - 1))
    if max_shift < 1:
        return X

    subkey1, subkey2, subkey3 = jax.random.split(key, 3)

    mask = jr.bernoulli(subkey1, p=k, shape=(batch, channels))

    p_val = jr.randint(subkey2, shape=(batch, channels), minval=1, maxval=max_shift + 1)

    direction = jr.choice(subkey3, jnp.array([-1, 1]), shape=(batch, channels))

    shifts = jnp.where(mask, p_val * direction, 0)

    indicies = (jnp.arange(length) - shifts[..., None]) % length

    x_t = jnp.swapaxes(X, -1, -2)

    rolled = jax.vmap(
        lambda x, shift: jnp.take_along_axis(x, shift, axis=-1),
        in_axes=(0, 0),
        out_axes=0,
    )(x_t, indicies)

    join = shifts % length
    before = (join - 1) % length
    rows = jnp.arange(batch)[:, None]
    cols = jnp.arange(channels)[None, :]
    edge = (rolled[rows, cols, before] + rolled[rows, cols, join]) / 2
    rolled = rolled.at[rows, cols, before].set(
        jnp.where(mask, edge, rolled[rows, cols, before])
    )
    rolled = rolled.at[rows, cols, join].set(
        jnp.where(mask, edge, rolled[rows, cols, join])
    )
    return jnp.swapaxes(rolled, -1, -2)


def moving_average(X: Array, k: float, *, key: PRNGKeyArray) -> Array:
    """Applies a uniform 1D moving-average low-pass filter along the temporal axis.

    Args:
        X: Input dataset array of shape `(num_samples, seq_len, feat_dim)`.
        k: Smoothing intensity in `[0.0, 1.0]` scaling the window width up to `seq_len`.
        key: JAX PRNG key (unused; kept for uniform generator signature).

    Returns:
        Smoothed dataset array of shape `(num_samples, seq_len, feat_dim)`.
    """
    l = X.shape[1]
    a = 1 / 3 if l >= 30 else 1.0

    win_size = round(a * l * k + 1)

    win_size = min(win_size, l)

    kernel = jnp.ones((win_size,)) / win_size

    def smooth(x):
        return jax.scipy.signal.convolve(x, kernel, mode="same")

    return jax.vmap(jax.vmap(smooth, in_axes=-1, out_axes=-1), in_axes=0, out_axes=0)(X)


def salt_pepper(X: Array, k: float, *, key: PRNGKeyArray) -> Array:
    """Injects salt-and-pepper impulse outliers (`0.0` or `1.0`) with total probability `k`.

    Args:
        X: Input dataset array of shape `(num_samples, seq_len, feat_dim)`.
        k: Total corruption probability in `[0.0, 1.0]` (`k / 2` set to `0.0`, `k / 2` set to `1.0`).
        key: JAX PRNG key for uniform threshold sampling.

    Returns:
        Corrupted dataset array of shape `(num_samples, seq_len, feat_dim)`.
    """
    draws = jr.uniform(key, shape=X.shape)
    return jnp.where(draws < k / 2, 0.0, jnp.where(draws < k, 1.0, X))


def _stl_one(x: Array, period: int) -> tuple[np.ndarray, ...]:
    """Fits Seasonal-Trend decomposition using LOESS (STL) on a 1D univariate series.

    Args:
        x: 1D time series array of shape `(seq_len,)`.
        period: Seasonal periodicity parameter passed to `statsmodels.tsa.seasonal.STL`.

    Returns:
        A 3-tuple `(trend, seasonal, resid)` of 1D NumPy arrays of shape `(seq_len,)`.
    """
    r = STL(x, period=period).fit()
    return r.trend, r.seasonal, r.resid


def _stl_window(x: Array, period: int) -> tuple[np.ndarray, ...]:
    """Applies STL decomposition independently across all channels of a single window.

    Args:
        x: Multivariate time series window of shape `(seq_len, feat_dim)`.
        period: Seasonal periodicity parameter.

    Returns:
        A 3-tuple `(trend, seasonal, resid)` of NumPy arrays each of shape `(seq_len, feat_dim)`.
    """
    out = [_stl_one(x[:, c], period) for c in range(x.shape[1])]
    return tuple(np.stack([o[i] for o in out], axis=-1) for i in range(3))


def stl_decompose(X: Array, period: int = 12, n_jobs: int = -1) -> tuple[Array, ...]:
    """Decomposes a batch of multivariate time series into trend, seasonal, and residual arrays via parallel STL.

    Args:
        X: Input dataset array of shape `(num_samples, seq_len, feat_dim)`.
        period: Seasonal periodicity passed to `STL` (defaults to `12`).
        n_jobs: Number of parallel worker processes for `joblib.Parallel` (defaults to `-1`).

    Returns:
        A 3-tuple `(trend, seasonal, resid)` of JAX arrays each of shape
        `(num_samples, seq_len, feat_dim)`.
    """
    data = np.asarray(X)
    out = Parallel(n_jobs=n_jobs)(
        delayed(_stl_window)(data[b], period) for b in range(data.shape[0])
    )
    return tuple(jnp.asarray(np.stack([o[i] for o in out])) for i in range(3))


def stl_recombine(
    t: Array, s: Array, r: Array, k: float, *, key: PRNGKeyArray
) -> Array:
    """Recombines STL trend, seasonal, and residual components with random multiplicative jitter.

    Scales each component per sample and channel by $1 + u \\cdot k$ where
    $u \\sim \\mathcal{U}(-1, 1)$.

    Args:
        t: Trend component array of shape `(num_samples, seq_len, feat_dim)`.
        s: Seasonal component array of shape `(num_samples, seq_len, feat_dim)`.
        r: Residual component array of shape `(num_samples, seq_len, feat_dim)`.
        k: Perturbation amplitude in `[0.0, 1.0]`.
        key: JAX PRNG key for sampling component scaling factors.

    Returns:
        Recombined dataset array of shape `(num_samples, seq_len, feat_dim)`.
    """
    u = (
        jax.random.uniform(key, (t.shape[0], 1, t.shape[2], 3), minval=-1, maxval=1) * k
        + 1
    )
    return u[..., 0] * s + u[..., 1] * t + u[..., 2] * r


def wavelet(X: Array, k: float, *, key: PRNGKeyArray) -> Array:
    """Attenuates low-frequency Daubechies-4 (`db4`) discrete wavelet approximation coefficients.

    Decomposes each channel via single-level DWT, scales the coarse approximation
    coefficients by `(1 - k)`, and reconstructs via inverse DWT.

    Args:
        X: Input dataset array of shape `(num_samples, seq_len, feat_dim)`.
        k: Coarse-coefficient attenuation factor in `[0.0, 1.0]`.
        key: JAX PRNG key (unused; kept for uniform generator signature).

    Returns:
        Wavelet-filtered dataset array of shape `(num_samples, seq_len, feat_dim)`.
    """

    def _trans(chan):
        coarse, detail = wt.dwt(chan, "db4")
        rec = wt.idwt((1 - k) * coarse, detail, "db4")
        return rec[: chan.shape[0]]

    return jax.vmap(jax.vmap(_trans, in_axes=1, out_axes=1))(X)

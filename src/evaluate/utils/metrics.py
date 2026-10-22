import statistics
from numpy.random import random_sample
import jax
import jax.numpy as jnp
from jaxtyping import Array
from functools import partial


def _distribution(x: Array, axis=0) -> tuple[Array, Array]:
    return x.mean(axis), jnp.cov(x, rowvar=False)


def fid(X: Array, X_syn: Array) -> Array:
    mu1, sigma1 = _distribution(X)
    mu2, sigma2 = _distribution(X_syn)

    ssdif = jnp.sum((mu1 - mu2) ** 2)

    covmean = jax.scipy.linalg.sqrtm(sigma1 @ sigma2)

    if jnp.iscomplexobj(covmean):
        covmean = jnp.real(covmean)

    return ssdif + jnp.trace(sigma1 + sigma2 - 2.0 * covmean)


def ed(X: Array, X_syn: Array) -> Array:
    n_sample = X.shape[0]
    n_series = X.shape[2]
    distance_eu = []

    def _distance(X, X_syn):
        total_distance_eu = 0
        for j in range(n_series):
            distance = jnp.linalg.norm(X[i, :, j] - X_syn[i, :, j])
            total_distance_eu += distance
        return total_distance_eu / n_series

    for i in range(n_sample):
        distance_eu.append(jax.jit(_distance)(X, X_syn))

    distance_eu = jnp.array(distance_eu)

    return distance_eu.mean()


def _bit_length(x: float):
    x = jnp.asarray(x)
    nbits = jnp.iinfo(x.dtype).bits
    return nbits - jax.lax.clz(jnp.abs(x))


def autocorrelation(X: Array, X_syn: Array, max_lag: int = 4) -> Array:
    def _auto(x: Array):
        x = x - x.mean(axis=1, keepdims=True)
        n_fft = 1 << _bit_length(2.0 * x.shape[1] - 1)
        F = jnp.fft.rfft(x, n=n_fft, axis=1)
        acov = jnp.fft.irfft(F * jnp.conj(F), n=n_fft, axis=1)[:, : max_lag + 1, :]
        return (acov / acov[:, :1, :] + 1e-9).mean(0)

    real_ac = _auto(X)
    syn_ac = _auto(X_syn)

    return jnp.mean((real_ac - syn_ac) ** 2)

def skew_kurt(x: Array, axis=1) -> tuple[Array, Array]:
    mu = x.mean(axis, keepdims=True)
    c = x - mu
    m2 = (c**2).mean(axis)
    m3 = (c**3).mean(axis)
    m4 = (c**4).mean(axis)
    skew = m3 / m2**1.5
    kurt = m4 / m2**2 - 3.0
    return skew, kurt


def _ts_features(x: Array):
    (skew, kurt) = skew_kurt(x)

    return jnp.concatenate(
        [
            jnp.mean(x, 1),
            jnp.std(x, 1),
            jnp.min(x, 1),
            jnp.max(x, 1),
            jnp.median(x, 1),
            skew,
            kurt,
        ]
    )


def acs(X: Array, X_syn: Array):
    F = jax.vmap(_ts_features, in_axes=(0))(jnp.stack((X, X_syn), axis=0))
    return jnp.mean(F[0] @ F[1].T / jnp.linalg.norm(F[0]) * jnp.linalg.norm(F[1]))


def dtw(X, X_syn):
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

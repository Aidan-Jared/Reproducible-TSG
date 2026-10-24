import jax
import jax.numpy as jnp
from jaxtyping import Array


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


def _histoLoss(
    X: Array,
    X_syn: Array,
    n_bins: int = 50,
) -> Array:
    def _hist(x, n_bins):
        a = x.min()
        b = x.max()
        b = jax.lax.cond(a == b, lambda b: b + 1e-5, lambda b: b, x.max())

        count, bins = jnp.histogram(x, bins=n_bins, range=(a, b))

        delta = bins[1] - bins[0]

        count = count / delta / (x.shape[0] * x.shape[1])
        return count, bins

    _hist_jit = jax.jit(_hist)
    densities = []
    locs = []
    deltas = []

    for i in range(X.shape[2]):
        temp_den = []
        temp_deltas = []
        temp_locs = []
        for j in range(X.shape[1]):
            x_ji = X[:, j, i].reshape(-1, 1)
            d, b = _hist_jit(x_ji, n_bins)
            temp_den.append(d)
            temp_deltas.append(b[1:2] - b[:1])
            temp_locs.append(0.5 * (b[1:] + b[:-1]))
        densities.append(temp_den)
        deltas.append(temp_deltas)
        locs.append(temp_locs)

    loss = []

    for i in range(X_syn.shape[2]):
        for j in range(X_syn.shape[1]):
            x_ji = X[:, j, i].reshape(-1, 1)
            den, _ = _hist_jit(x_ji, n_bins=len(densities[i][j]))
            loss.append(jnp.abs(den - densities[i][j]).mean(0))
    return jnp.stack(loss)


def mdd(X: Array, X_syn: Array, n_bins: int = 50) -> Array:
    return _histoLoss(X[:, 1:, :], X_syn[:, 1:, :], n_bins=n_bins).item()


def acd(X: Array, X_syn: Array, max_lag: int = 64) -> Array:
    def _acf(x: Array, max_lag: int):
        x = x - x.mean((0, 1))
        std = jnp.var(x, axis=(0, 1))

        acf = []

        for i in range(max_lag):
            y = jax.lax.cond(
                i > 0,
                lambda x, i: x[:, i:] * x[:, :-i],
                lambda x, i: jnp.pow(x, 2),
                x,
                i,
            )

            acf.append(jnp.mean(y, (0, 1)) / std)
        return jnp.stack(acf)

    acf_real = _acf(X, max_lag)
    acf_syn = _acf(X_syn, max_lag)

    return acf_syn - acf_real


def _center(x):
    return x - x.mean((0, 1), keepdims=True)


def sd(X, X_syn) -> float:
    def _skew(x):
        x = _center(x)
        x3 = jnp.pow(x, 3).mean((0, 1), keepdims=True)
        x3_std = jnp.pow(x.std((0, 1), keepdims=True), 3)
        return (x3 / x3_std)[0, 0]

    skew_real = _skew(X)
    skew_syn = _skew(X_syn)

    return jnp.mean(skew_syn - skew_real).item()


def kd(X: Array, X_syn: Array) -> float:
    def _kur(x):
        x = _center(x)
        x4 = jnp.pow(x, 4).mean((0, 1), keepdims=True)
        x4_std = jnp.pow(x.var((0, 1), keepdims=True), 2)
        return ((x4 / x4_std) - 3)[0, 0]

    kur_real = _kur(X)
    kur_syn = _kur(X_syn)

    return jnp.mean(kur_syn - kur_real).item()

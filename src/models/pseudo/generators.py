import jax
import jax.numpy as jnp
import jax.random as jr
import jaxwavelets as wt
from jaxtyping import Array, PRNGKeyArray
from statsmodels.tsa.seasonal import STL


def gaussian_noise(X: Array, k: float, *, key: PRNGKeyArray):
    noise = (k / 2) * jr.normal(key, shape=X.shape, dtype=jnp.float32)
    return X + noise


def misalignment(X: Array, k: float, *, key: PRNGKeyArray):
    assert X.ndim > 1

    batch, length, channels = X.shape
    max_shift = int(k * (length - 1))
    if max_shift < 1:
        return X

    subkey1, subkey2, subkey3 = jax.random.split(key, 3)

    mask = jr.bernoulli(subkey1, p=k, shape=(batch, channels))

    p_val = jr.randint(subkey2, shape=(batch, channels), minval=1, maxval=max_shift)

    direction = jr.choice(subkey3, jnp.array([-1, 1]), shape=(batch, channels))

    shifts = jnp.where(mask, p_val * direction, 0)

    indicies = (jnp.arange(length) - shifts[..., None]) % length

    x_t = jnp.swapaxes(X, -1, -2)

    rolled = jax.vmap(
        lambda x, shift: jnp.take_along_axis(x, shift, axis=-1),
        in_axes=(0, 0),
        out_axes=0,
    )(x_t, indicies)

    return jnp.swapaxes(rolled, -1, -2)


def moving_average(X: Array, k: float, *, key: PRNGKeyArray):
    l = X.shape[2]
    a = 1 / 30 if l >= 30 else 1.0

    win_size = int(a * l * k + 1)

    win_size = min(win_size, l)

    kernel = jnp.ones((win_size,)) / win_size

    def smooth(x):
        return jax.scipy.signal.convolve(x, kernel, mode="same")

    return jax.vmap(jax.vmap(smooth, in_axes=-1, out_axes=-1), in_axes=0, out_axes=0)(X)


def salt_pepper(X: Array, k: float, *, key: PRNGKeyArray):
    subkey1, subkey2 = jax.random.split(key)

    ones = jr.bernoulli(subkey1, p=k / 2, shape=X.shape)
    zeros = jr.bernoulli(subkey2, p=k / 2, shape=X.shape)

    X = jnp.where(~ones, X, 1.0)
    X = jnp.where(~zeros, X, 0.0)
    return X


def stl(X: Array, k: float, *, key: PRNGKeyArray):
    batch, _, channels = X.shape

    t = jnp.zeros_like(X)
    s = jnp.zeros_like(X)
    r = jnp.zeros_like(X)
    for b in range(batch):
        for c in range(channels):
            stl = STL(X[b, :, c], period = 12)

            res = stl.fit()

            t = t.at[b, :, c].set(res.trend)
            r = r.at[b, :, c].set(res.resid)
            s = s.at[b, :, c].set(res.seasonal)

    u = jr.uniform(key, (3,), minval=-1, maxval=1) * k + 1

    return u[0] * s + u[1] * t + u[2] * r


def wavelet(X: Array, k: float, *, key: PRNGKeyArray):
    def _trans(chan):
        coeffs = wt.wavedec2(chan, wavelet="db4", level=1)

        modified_coef = [coeffs[0] * k] + list(coeffs[1:])

        rec = wt.waverec2(modified_coef, wavelet="db4")
        return rec[: chan.shape[0]]

    return jax.vmap(_trans, in_axes=-1, out_axes=-1)(X)

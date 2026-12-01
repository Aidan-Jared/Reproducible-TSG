import jax
import jax.numpy as jnp
import jax.random as jr
import jaxwavelets as wt
import numpy as np
from jaxtyping import Array, PRNGKeyArray
from joblib import Parallel, delayed
from statsmodels.tsa.seasonal import STL


def just_copy_shuffle(X: Array, k: float, replace: bool = False, *, key: PRNGKeyArray):
    """
    Copy and shuffle kappa training records, optionally sampling with replacement.
    if kappa is 0.0 the input is returned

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


def subset_copy(X: Array, k: float, *, key: PRNGKeyArray):
    """Repeat a random subset while retaining every selected record."""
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


def copy_mixture(X: Array, X_syn: Array, k: float, *, key: PRNGKeyArray):
    if k == 0.0:
        return X_syn
    if k == 1.0:
        return X

    subset = int(X.shape[0] * k)

    k1, k2 = jr.split(key)

    rows = jr.permutation(k1, X.shape[0])[:subset]
    donors = jr.permutation(k2, X.shape[0])[:subset]

    return X_syn.at[rows].set(X[donors])


def segment_copy(X: Array, X_syn: Array, k: float, *, key: PRNGKeyArray):
    if k == 0.0:
        return X_syn
    if k == 1.0:
        return X

    n, length, C = X.shape

    budget = max(1, int(round(length * k)))
    block = max(1, int(round(length * k / 2)))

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


def channel_shuffle(X: Array, k: float, *, key: PRNGKeyArray):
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


def time_shuffle(X: Array, k: float, block_size: int = 1, *, key: PRNGKeyArray):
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


def gaussian_noise(X: Array, k: float, *, key: PRNGKeyArray):
    noise = jnp.sqrt(k / 2) * jr.normal(key, shape=X.shape, dtype=X.dtype)
    return X + noise


def misalignment(X: Array, k: float, *, key: PRNGKeyArray):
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


def moving_average(X: Array, k: float, *, key: PRNGKeyArray):
    l = X.shape[1]
    a = 1 / 3 if l >= 30 else 1.0

    win_size = int(round(a * l * k + 1))

    win_size = min(win_size, l)

    kernel = jnp.ones((win_size,)) / win_size

    def smooth(x):
        return jax.scipy.signal.convolve(x, kernel, mode="same")

    return jax.vmap(jax.vmap(smooth, in_axes=-1, out_axes=-1), in_axes=0, out_axes=0)(X)


def salt_pepper(X: Array, k: float, *, key: PRNGKeyArray):
    draws = jr.uniform(key, shape=X.shape)
    return jnp.where(draws < k / 2, 0.0, jnp.where(draws < k, 1.0, X))


def _stl_one(x, period):
    r = STL(x, period=period).fit()
    return r.trend, r.seasonal, r.resid


def _stl_window(x, period):
    out = [_stl_one(x[:, c], period) for c in range(x.shape[1])]
    return tuple(np.stack([o[i] for o in out], axis=-1) for i in range(3))


def stl_decompose(X: Array, period=12, n_jobs=-1):
    data = np.asarray(X)
    out = Parallel(n_jobs=n_jobs)(
        delayed(_stl_window)(data[b], period) for b in range(data.shape[0])
    )
    return tuple(jnp.asarray(np.stack([o[i] for o in out])) for i in range(3))


def stl_recombine(t, s, r, k, *, key):
    u = jax.random.uniform(key, (t.shape[0], 1, t.shape[2], 3),
                           minval=-1, maxval=1) * k + 1
    return u[..., 0] * s + u[..., 1] * t + u[..., 2] * r


def wavelet(X: Array, k: float, *, key: PRNGKeyArray):
    def _trans(chan):
        coarse, detail = wt.dwt(chan, "db4")
        rec = wt.idwt((1 - k) * coarse, detail, "db4")
        return rec[: chan.shape[0]]

    return jax.vmap(jax.vmap(_trans, in_axes=1, out_axes=1))(X)

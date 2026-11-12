import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, PRNGKeyArray, PyTree
from optax import GradientTransformationExtraArgs, adamw
from tqdm import tqdm

from src.utils import dataloader

from .ts2vec import TS2Encoder

jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)


def model_forward(
    model: TS2Encoder,
    X: Array,
    key: PRNGKeyArray,
    mask: None | str = None,
) -> Array:
    return model(X, mask, key=key)


def _swa(swa_model, current_model, averaged):
    averaged += 1
    swa_param, swa_static = eqx.partition(swa_model, eqx.is_inexact_array)
    cur_param, _ = eqx.partition(current_model, eqx.is_inexact_array)

    updated_params = jax.tree.map(
        lambda s, c: s + (c - s) / averaged, swa_param, cur_param
    )

    return eqx.combine(updated_params, swa_static), averaged


def build_TS2Vec(
    input_dims: int,
    output_dims: int = 320,
    hidden_dims: int = 64,
    depth: int = 10,
    lr: float = 0.001,
    *,
    key: PRNGKeyArray,
) -> tuple[TS2Encoder, GradientTransformationExtraArgs, PyTree]:
    model = TS2Encoder(input_dims, output_dims, hidden_dims, depth, key=key)

    optim = adamw(lr, weight_decay=0.01)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))
    return model, optim, opt_state


def _pad_nan(x: Array, left: int, right: int, axis: int = 1) -> Array:
    pad = [(0, 0)] * x.ndim
    pad[axis] = (left, right)
    return jnp.pad(x, pad, constant_values=jnp.nan)


def pad_nan_to_target(
    array: Array, target_len: int, axis: int = 0, both_side: bool = False
) -> Array:
    pad_size = target_len - array.shape[axis]
    if pad_size <= 0:
        return array
    npad = [(0, 0)] * array.ndim
    if both_side:
        npad[axis] = (pad_size // 2, pad_size - pad_size // 2)
    else:
        npad[axis] = (0, pad_size)
    return jnp.pad(array, pad_width=npad, mode="constant", constant_values=jnp.nan)


def split_with_nan(array: Array, sections: int, axis: int = 0) -> list[Array]:
    assert jnp.issubdtype(array.dtype, jnp.floating)
    array: list[Array] = jnp.array_split(array, sections, axis)
    target_len = array[0].shape[axis]
    for i in range(len(array)):
        array[i] = pad_nan_to_target(array[i], target_len, axis=axis)
    return array


def centerize_vary_len_series(x: Array) -> Array:
    prefix_zeros = jnp.argmax(~jnp.isnan(x).all(-1), axis=1)
    suffix_zeros = jnp.argmax(~jnp.isnan(x[:, ::-1]).all(-1), axis=1)
    offset = (prefix_zeros + suffix_zeros) // 2 - prefix_zeros
    rows, column_idx = jnp.ogrid[: x.shape[0], : x.shape[1]]
    offset = offset.at[offset < 0].add(x.shape[1])
    column_idx = column_idx - offset[:, jnp.newaxis]
    return x[rows, column_idx]


def _max_pool(x, kernel, stride=1, pad=0):  # x: (B, T, C), pools over T
    return jax.lax.reduce_window(
        x,
        -jnp.inf,
        jax.lax.max,
        (1, kernel, 1),
        (1, stride, 1),
        ((0, 0), (pad, pad), (0, 0)),
    )


def instance_contrastive_loss(z1, z2):
    B = z1.shape[0]
    if B == 1:  # static: plain if, no lax.cond
        return jnp.zeros((), z1.dtype)
    z = jnp.swapaxes(jnp.concatenate((z1, z2), axis=0), 0, 1)  # (T, 2B, C)
    sim = z @ jnp.swapaxes(z, 1, 2)
    logits = jnp.tril(sim, k=-1)[:, :, :-1] + jnp.triu(sim, k=1)[:, :, 1:]
    logits = -jax.nn.log_softmax(logits, axis=-1)
    i = jnp.arange(B)
    return (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2


def temporal_contrastive_loss(z1, z2):
    T = z1.shape[1]
    if T == 1:
        return jnp.zeros((), z1.dtype)
    z = jnp.concatenate((z1, z2), axis=1)  # concat over TIME: (B, 2T, C)
    sim = z @ jnp.swapaxes(z, 1, 2)
    logits = jnp.tril(sim, k=-1)[:, :, :-1] + jnp.triu(sim, k=1)[:, :, 1:]
    logits = -jax.nn.log_softmax(logits, axis=-1)
    t = jnp.arange(T)
    return (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2


def hierarchial_contrastive_loss(z1, z2, alpha=0.5, temporal_unit=0):
    loss, d = jnp.zeros((), jnp.float32), 0
    while z1.shape[1] > 1:
        if alpha != 0:
            loss += alpha * instance_contrastive_loss(z1, z2)
        if d >= temporal_unit and 1 - alpha != 0:  # static python conditions
            loss += (1 - alpha) * temporal_contrastive_loss(z1, z2)
        d += 1
        z1 = _max_pool(z1, 2, stride=2)  # torch default stride == kernel
        z2 = _max_pool(z2, 2, stride=2)
    if z1.shape[1] == 1 and alpha != 0:
        loss += alpha * instance_contrastive_loss(z1, z2)
        d += 1
    return loss / d


def _take_per_row(A: Array, idx: Array, num_elem: int) -> Array:  # num_elem: python int
    take = lambda row, i: jax.lax.dynamic_slice_in_dim(row, i, num_elem, axis=0)
    return jax.vmap(take)(A, idx)


def _draw_crops(key, n, ts_l, lo, q):
    """n triples (crop_l, a, b) from one key, as python ints. a + crop_l + b <= ts_l."""
    k1, k2, k3 = jax.random.split(key, 3)
    l = jax.random.randint(k1, (n,), lo, ts_l + 1)
    a = jax.random.randint(k2, (n,), 0, ts_l - l + 1)
    b = jax.random.randint(k3, (n,), 0, ts_l - l - a + 1)
    l, a, b = (np.asarray(v) for v in jax.device_get((l, a, b)))
    l = np.maximum(lo, l // q * q)  # quantizing down keeps a + l + b <= ts_l
    a, b = a // q * q, b // q * q
    return list(zip(l.tolist(), a.tolist(), b.tolist()))


def train_TS2Vec(
    model,
    optim,
    opt_state,
    train_data,
    n_epochs=None,
    n_iters=None,
    batch_size=16,
    temporal_unit=0,
    max_train_length=None,
    crop_quantum=1,
    *,
    seed,
    key,
):
    assert train_data.ndim == 3
    if n_iters is None and n_epochs is None:
        n_iters = 200 if train_data.size <= 100_000 else 600

    if max_train_length is not None:
        sections = train_data.shape[1] // max_train_length
        if sections >= 2:
            train_data = jnp.concatenate(
                split_with_nan(train_data, sections, axis=1), axis=0
            )
    # shard = Sharding()
    bs = min(batch_size, len(train_data))
    # bs -= bs % shard.n
    loader = iter(
        dataloader(
            train_data,
            # shard,
            num_epochs=None,
            batch_size=bs,
            seed=seed,
            repeat=True,
        )
    )

    swa_model = model
    n = 0
    steps_per_epoch = max(1, len(train_data) // bs)
    total = min(
        ([n_epochs * steps_per_epoch] if n_epochs is not None else [])
        + ([n_iters] if n_iters is not None else [])
    )

    ts_l = min(train_data.shape[1], max_train_length or train_data.shape[1])
    lo = 2 ** (temporal_unit + 1)

    q = max(1, ts_l // 4)
    key, k_crops, k_steps = jax.random.split(key, 3)
    crops = _draw_crops(k_crops, total, ts_l, lo, q)
    step_keys = jax.random.split(k_steps, total)

    @eqx.filter_jit
    def step(model, opt_state, x, key, crop_l, a, b):  # ints -> static
        k_win, k_s, k1, k2 = jax.random.split(key, 4)
        if x.shape[1] > ts_l:
            off = jax.random.randint(k_win, (), 0, x.shape[1] - ts_l + 1)
            x = jax.lax.dynamic_slice_in_dim(x, off, ts_l, axis=1)
        B = x.shape[0]
        s = jax.random.randint(
            k_s, (B,), a, ts_l - crop_l - b + 1
        )  # per-row overlap start

        def loss_fn(model):
            v1 = _take_per_row(x, s - a, a + crop_l)
            v2 = _take_per_row(x, s, crop_l + b)
            fwd = jax.vmap(model_forward, in_axes=(None, 0, 0))
            out1 = fwd(model, v1, jax.random.split(k1, B))[:, -crop_l:]
            out2 = fwd(model, v2, jax.random.split(k2, B))[:, :crop_l]
            return hierarchial_contrastive_loss(out1, out2, temporal_unit=temporal_unit)

        loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
        updates, opt_state = optim.update(
            grads, opt_state, eqx.filter(model, eqx.is_inexact_array)
        )
        return eqx.apply_updates(model, updates), opt_state, loss

    losses, loss_log = [], []
    for i in tqdm(range(total)):
        model, opt_state, loss = step(
            model, opt_state, next(loader), step_keys[i], *crops[i]
        )
        swa_model, n = _swa(swa_model, model, n)
        losses.append(loss)  # stays on device
        if (i + 1) % steps_per_epoch == 0:
            loss_log.append(float(jnp.mean(jnp.stack(losses))))
            losses = []
    return swa_model


def eval_with_pooling(
    model,
    x: Array,
    mask=None,
    slicing=None,
    encoding_window="full_series",
    *,
    key: PRNGKeyArray,
):
    out = jax.vmap(model_forward, in_axes=(None, 0, None, 0))(model, x, key, mask)
    sl = slicing if slicing is not None else slice(None)

    if encoding_window == "full_series":
        out = out[:, sl]
        return out.max(axis=1)  # (B, C)

    if isinstance(encoding_window, int):
        out = _max_pool(out, encoding_window, 1, encoding_window // 2)
        if encoding_window % 2 == 0:
            out = out[:, :-1]
        return out[:, sl]

    if encoding_window == "multiscale":
        reprs, p = [], 0
        while (1 << p) + 1 < out.shape[1]:  # static shape, so Python loop is fine
            t_out = _max_pool(out, (1 << (p + 1)) + 1, 1, 1 << p)
            reprs.append(t_out[:, sl])
            p += 1
        return jnp.concatenate(reprs, axis=-1)

    return out[:, sl]


def encode_TS2Vec(
    model,
    data: Array,
    mask: str | None = None,
    encoding_window="full_series",
    causal: bool = False,
    sliding_length: int | None = None,
    sliding_padding: int = 0,
    batch_size: int = 16,
    *,
    key: PRNGKeyArray,
) -> Array:
    assert data.ndim == 3
    n_samples, ts_l, _ = data.shape

    model = eqx.nn.inference_mode(model)

    @eqx.filter_jit
    def run(model, x, slicing, window, mask, key):
        return eval_with_pooling(model, x, mask, slicing, window, key=key)

    outputs = []
    epochs = n_samples // batch_size
    loader = dataloader(data, batch_size=batch_size, seed=None, num_epochs=epochs)
    pbar = tqdm(zip(range(epochs), loader), total=epochs)
    for _, x in pbar:
        key, subkey = jax.random.split(key)
        if sliding_length is None:
            out = run(model, x, None, encoding_window, mask, key=subkey)
        else:
            win = None if encoding_window == "full_series" else encoding_window
            reprs = []
            for i in range(0, ts_l, sliding_length):
                key, subkey = jax.random.split(key)
                l = i - sliding_padding
                r = i + sliding_length + (sliding_padding if not causal else 0)
                x_sl = _pad_nan(
                    x[:, max(l, 0) : min(r, ts_l)],
                    left=-l if l < 0 else 0,
                    right=r - ts_l if r > ts_l else 0,
                )
                reprs.append(
                    run(
                        model,
                        x_sl,
                        slice(sliding_padding, sliding_padding + sliding_length),
                        win,
                        mask,
                        subkey,
                    )
                )
            out = jnp.concatenate(reprs, axis=1)
            if encoding_window == "full_series":
                out = out.max(axis=1)

        outputs.append(out)

    return jnp.concatenate(outputs, axis=0)

import equinox as eqx
import grain
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray, PyTree
from optax import GradientTransformationExtraArgs, adamw
from tqdm import tqdm

from .ts2vec import TS2Encoder
from src.utils.dataloader import dataloader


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

    swa_model = model
    model, _ = _swa(swa_model, model, 0)
    optim = adamw(lr)
    opt_state = optim.init(eqx.partition(model, eqx.is_array_like)[0])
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
    return jnp.pad(array, pad_width=pad_size, mode="constant", constant_values=jnp.nan)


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


@jax.jit
def _take_per_row(A: Array, idx: Array, num_elem: int):
    all_idx = idx[:, None] + jnp.arange(num_elem)
    return A[jnp.arange(all_idx.shape[0])[:, None], all_idx]


def instance_contrastive_loss(z1: Array, z2: Array) -> Array:
    B = z1.shape[0]

    def _false(z1, z2):
        z = jnp.concat((z1, z2), axis=0)
        z = z.transpose(0, 1)
        sim = jnp.matmul(z, z.transpose(1, 2))
        logits = jnp.tril(sim, k=-1)[:, :, :-1]
        logits += jnp.triu(sim, k=1)[:, :, 1:]
        logits = -jax.nn.log_softmax(logits, axis=-1)

        i = jnp.arange(B)
        return (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2

    return jax.lax.cond(
        B == 1, lambda z1, z2: jnp.array(0, dtype=z1.dtype), _false, z1, z2
    )


def temporal_contrastive_loss(z1: Array, z2: Array):
    T = z1.shape[1]

    def _false(z1, z2):
        z = jnp.concat((z1, z2), axis=0)
        sim = jnp.matmul(z, z.transpose(1, 2))
        logits = jnp.tril(sim, k=-1)[:, :, :-1]
        logits += jnp.triu(sim, k=1)[:, :, 1:]
        logits = -jax.nn.log_softmax(logits, axis=1)

        t = jnp.arange(T)
        return (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2

    return jax.lax.cond(
        T == 1, lambda z1, z2: jnp.array(0, dtype=z1.dtype), _false, z1, z2
    )


def _max_pool(x: Array, kernel: int, stride: int = 1, pad: int = 0) -> Array:
    # x: (B, T, C), pools over T. Padding is -inf so it never wins the max.
    return jax.lax.reduce_window(
        x,
        -jnp.inf,
        jax.lax.max,
        window_dimensions=(1, kernel, 1),
        window_strides=(1, stride, 1),
        padding=((0, 0), (pad, pad), (0, 0)),
    )


def hierarchial_contrastive_loss(
    z1: Array, z2: Array, alpha=0.5, temporal_unit=0
) -> Array:
    loss = jnp.array(0, jnp.float32)
    d = 0
    while z1.shape[1] > 1:
        if alpha != 0:
            loss += alpha * instance_contrastive_loss(z1, z2)
        if 1 - alpha >= 0:
            loss += jax.lax.cond(
                d >= temporal_unit,
                lambda z1, z2: (1 - alpha) * temporal_contrastive_loss(z1, z2),
                lambda z1, z2: 0,
            )
        d += 1
        z1 = _max_pool(z1, 2).transpose(1, 2)
        z2 = _max_pool(z2, 2).transpose(1, 2)
    if z1.shape[1] == 1:
        if alpha != 0:
            loss += alpha * instance_contrastive_loss(z1, z2)
        d += 1
    return loss / d


def train_TS2Vec(
    model: TS2Encoder,
    optim: GradientTransformationExtraArgs,
    opt_state: PyTree,
    train_data: Array,
    n_epochs: int | None = None,
    n_iters: int | None = None,
    batch_size: int = 16,
    temporal_unit: int = 0,
    max_train_length: int | None = None,
    *,
    seed: int,
    key: PRNGKeyArray,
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
    temporal_missing = jnp.isnan(train_data).all(2).any(1)
    if temporal_missing[0] or temporal_missing[-1]:
        train_data = centerize_vary_len_series(train_data)

    train_data = train_data[~jnp.isnan(train_data).all(2).all(1)]

    train_loader = dataloader(
        train_data, num_epochs=n_epochs, batch_size=batch_size, seed=seed
    )

    epoch = 0
    cum_loss = jnp.zeros((1,), jnp.float32)
    loss_log = []

    while True:
        batch = 0
        if (n_epochs is not None and epoch >= n_epochs) or (
            n_iters is not None and epoch >= n_iters
        ):
            break
        pbar = tqdm(train_loader, total=len(train_loader))
        for batch in pbar:
            x = batch[0]

            def _epoch(x, key):
                ts_l = x.shape[1]
                if max_train_length is not None and ts_l > max_train_length:
                    subkey, key = jax.random.split(key)
                    window_offset = jax.random.randint(
                        subkey, shape=(1,), minval=0, maxval=ts_l - max_train_length + 1
                    )
                    x = x[:, window_offset : window_offset + max_train_length]
                subkey1, subkey2, subkey3, subkey4, subkey5, key = jax.random.split(
                    key, 6
                )
                crop_l = jax.random.randint(
                    subkey1, (1,), 2 ** (temporal_unit + 1), ts_l + 1
                )
                crop_left = jax.random.randint(subkey2, (1,), 0, ts_l - crop_l + 1)
                crop_right = crop_l + crop_left

                crop_eleft = jax.random.randint(subkey3, (1,), 0, crop_left + 1)
                crop_eright = jax.random.randint(subkey4, (1,), crop_right, ts_l + 1)
                crop_offset = jax.random.randint(
                    subkey5, x.size(0), -crop_eleft, ts_l - crop_eright + 1
                )

                def _forward(model, x, *, key):
                    subkey1, subkey2 = jax.random.split(key)

                    out1 = jax.vmap(model_forward, in_axes=(None, 0, 0, None))(
                        model,
                        _take_per_row(
                            x, crop_offset + crop_eleft, crop_right - crop_eleft
                        ),
                        jax.random.split(subkey1, x.shape[0]),
                    )
                    out1 = out1[:, -crop_l:]

                    out2 = jax.vmap(model_forward, in_axes=(None, 0, 0, None))(
                        model,
                        _take_per_row(
                            x, crop_offset + crop_left, crop_eright - crop_left
                        ),
                        jax.random.split(subkey2, x.shape[0]),
                    )

                    return hierarchial_contrastive_loss(
                        out1, out2, temporal_unit=temporal_unit
                    )

                subkey, key = jax.random.split(key)
                loss, grads = eqx.filter_value_and_grad(_forward)(model, x, key=subkey)
                return loss, grads, key

            loss, grads, key = jax.jit(_epoch)(x, key)

            updates = optim.update(
                grads, opt_state, eqx.filter(model, eqx.is_array_like)
            )

            model = eqx.apply_updates(model, updates)

            cum_loss += loss
            batch += 1
        cum_loss /= batch
        loss_log.append(cum_loss)
        epoch += 1
    return loss_log


def eval_with_pooling(
    model, x: Array, mask=None, slicing=None, encoding_window=None, *, key: PRNGKeyArray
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
    encoding_window=None,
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
    def fwd(x, slicing, window):
        return eval_with_pooling(model, x, mask, slicing, window, key=key)

    def run(x, slicing, window):
        return jnp.asarray(
            eqx.filter_jit(
                lambda x_: eval_with_pooling(model, x_, mask, slicing, window, key=key)
            )(x)
        )

    outputs = []
    loader = dataloader(data, batch_size=batch_size, seed=None)
    pbar = tqdm(loader, total=len(loader))
    for batch in pbar:
        x = batch[0]

        if sliding_length is None:
            out = run(x, None, encoding_window)
        else:
            win = None if encoding_window == "full_series" else encoding_window
            reprs = []
            for i in range(0, ts_l, sliding_length):
                l = i - sliding_padding
                r = i + sliding_length + (sliding_padding if not causal else 0)
                x_sl = _pad_nan(
                    x[:, max(l, 0) : min(r, ts_l)],
                    left=-l if l < 0 else 0,
                    right=r - ts_l if r > ts_l else 0,
                )
                reprs.append(
                    run(
                        x_sl,
                        slice(sliding_padding, sliding_padding + sliding_length),
                        win,
                    )
                )
            out = jnp.concatenate(reprs, axis=1)
            if encoding_window == "full_series":
                out = out.max(axis=1)

        outputs.append(out)

    return jnp.concatenate(outputs, axis=0)

"""Hierarchical contrastive losses, training loop, and inference encoders for TS2Vec in JAX.

Based on the paper:
    Zhihan Yue, Yujing Wang, Juanyong Duan, Tianmeng Yang, Congrui Huang, Yunfei Tong,
    and Bixiong Xu,
    "TS2Vec: Towards Universal Representation of Time Series,"
    in *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)*, 2022.
    arXiv: https://arxiv.org/abs/2106.10466

Adapted from the official PyTorch implementation:
    https://github.com/zhihanyue/ts2vec
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, PRNGKeyArray, PyTree
from optax import GradientTransformationExtraArgs, adamw
from tqdm import tqdm

from src.utils import dataloader

from .ts2vec import TS2Encoder

# this improves speed by chaching compiled loops
jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)


def model_forward(
    model: TS2Encoder,
    X: Array,
    key: PRNGKeyArray,
    mask: None | str = None,
) -> Array:
    """Invokes `TS2Encoder` forward pass on a single time series.

    Args:
        model: `TS2Encoder` Equinox module.
        X: Single input sequence of shape `(seq_len, input_dims)`.
        key: JAX PRNG key for masking and dropout.
        mask: Optional masking mode override (`"binomial"` or `"all_true"`).

    Returns:
        Encoded sequence of shape `(seq_len, output_dims)`.
    """
    return model(X, mask, key=key)


def _swa(swa_model: PyTree, current_model: PyTree, averaged: int) -> tuple[PyTree, int]:
    """Updates Stochastic Weight Averaging (SWA) model parameters online.

    Args:
        swa_model: Running weight-averaged `TS2Encoder` module.
        current_model: Newly updated `TS2Encoder` module at the current step.
        averaged: Number of checkpoints averaged prior to this update.

    Returns:
        A 2-tuple `(updated_swa_model, updated_count)`.
    """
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
    """Constructs a `TS2Encoder` along with its AdamW optimizer and initial optimizer state.

    Args:
        input_dims: Number of input time-series variables/channels.
        output_dims: Output representation dimensionality.
        hidden_dims: Hidden channel dimension of the dilated convolutional blocks.
        depth: Number of hidden residual convolution blocks.
        lr: AdamW learning rate.
        key: JAX PRNG key for model initialization.

    Returns:
        A 3-tuple `(model, optim, opt_state)`.
    """
    model = TS2Encoder(input_dims, output_dims, hidden_dims, depth, key=key)

    optim = adamw(lr, weight_decay=0.01)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))
    return model, optim, opt_state


def _pad_nan(x: Array, left: int, right: int, axis: int = 1) -> Array:
    """Pads an array with `NaN` values on the left and right along a chosen axis.

    Args:
        x: Input array.
        left: Number of `NaN` elements prepended along `axis`.
        right: Number of `NaN` elements appended along `axis`.
        axis: Axis along which padding is applied.

    Returns:
        `NaN`-padded array.
    """
    pad = [(0, 0)] * x.ndim
    pad[axis] = (left, right)
    return jnp.pad(x, pad, constant_values=jnp.nan)


def pad_nan_to_target(
    array: Array, target_len: int, axis: int = 0, both_side: bool = False
) -> Array:
    """Pads `array` with `NaN` values up to `target_len` along `axis`.

    Args:
        array: Input array.
        target_len: Desired minimum length along `axis`.
        axis: Axis along which padding is added.
        both_side: If `True`, centers `array` with symmetric `NaN` padding; otherwise right-pads.

    Returns:
        Array of length at least `target_len` along `axis`.
    """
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
    """Splits a floating-point array into `sections` chunks and `NaN`-pads each to equal length.

    Args:
        array: Floating-point input array.
        sections: Number of sections to split into.
        axis: Axis along which to split.

    Returns:
        List of `sections` equal-length arrays padded with trailing `NaN` values.
    """
    assert jnp.issubdtype(array.dtype, jnp.floating)
    array: list[Array] = jnp.array_split(array, sections, axis)
    target_len = array[0].shape[axis]
    for i in range(len(array)):
        array[i] = pad_nan_to_target(array[i], target_len, axis=axis)
    return array


def centerize_vary_len_series(x: Array) -> Array:
    """Circularly shifts variable-length `NaN`-padded sequences so valid observations are centered.

    Args:
        x: Batch of `NaN`-padded time series of shape `(batch_size, seq_len, feat_dim)`.

    Returns:
        Centered batch of shape `(batch_size, seq_len, feat_dim)`.
    """
    prefix_zeros = jnp.argmax(~jnp.isnan(x).all(-1), axis=1)
    suffix_zeros = jnp.argmax(~jnp.isnan(x[:, ::-1]).all(-1), axis=1)
    offset = (prefix_zeros + suffix_zeros) // 2 - prefix_zeros
    rows, column_idx = jnp.ogrid[: x.shape[0], : x.shape[1]]
    offset = offset.at[offset < 0].add(x.shape[1])
    column_idx = column_idx - offset[:, jnp.newaxis]
    return x[rows, column_idx]


def _max_pool(x: Array, kernel: int, stride: int = 1, pad: int = 0) -> Array:
    """Applies 1D max pooling along the temporal axis (`axis=1`) of a `(B, T, C)` tensor.

    Args:
        x: Input tensor of shape `(batch_size, seq_len, channels)`.
        kernel: Temporal pooling window size.
        stride: Temporal pooling stride.
        pad: Symmetric zero/`-inf` padding applied to both ends of the temporal axis.

    Returns:
        Max-pooled tensor of shape `(batch_size, pooled_len, channels)`.
    """
    return jax.lax.reduce_window(
        x,
        -jnp.inf,
        jax.lax.max,
        (1, kernel, 1),
        (1, stride, 1),
        ((0, 0), (pad, pad), (0, 0)),
    )


def instance_contrastive_loss(z1: Array, z2: Array) -> Array:
    """Computes instance-wise InfoNCE contrastive loss across batch instances at each timestep.

    Args:
        z1: First augmented view representations of shape `(batch_size, seq_len, output_dims)`.
        z2: Second augmented view representations of shape `(batch_size, seq_len, output_dims)`.

    Returns:
        Scalar instance contrastive loss (returns `0.0` when `batch_size == 1`).
    """
    B = z1.shape[0]
    if B == 1:  # static: plain if, no lax.cond
        return jnp.zeros((), z1.dtype)
    z = jnp.swapaxes(jnp.concatenate((z1, z2), axis=0), 0, 1)  # (T, 2B, C)
    sim = z @ jnp.swapaxes(z, 1, 2)
    logits = jnp.tril(sim, k=-1)[:, :, :-1] + jnp.triu(sim, k=1)[:, :, 1:]
    logits = -jax.nn.log_softmax(logits, axis=-1)
    i = jnp.arange(B)
    return (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2


def temporal_contrastive_loss(z1: Array, z2: Array) -> Array:
    """Computes temporal InfoNCE contrastive loss across timesteps within each instance.

    Args:
        z1: First augmented view representations of shape `(batch_size, seq_len, output_dims)`.
        z2: Second augmented view representations of shape `(batch_size, seq_len, output_dims)`.

    Returns:
        Scalar temporal contrastive loss (returns `0.0` when `seq_len == 1`).
    """
    T = z1.shape[1]
    if T == 1:
        return jnp.zeros((), z1.dtype)
    z = jnp.concatenate((z1, z2), axis=1)  # concat over TIME: (B, 2T, C)
    sim = z @ jnp.swapaxes(z, 1, 2)
    logits = jnp.tril(sim, k=-1)[:, :, :-1] + jnp.triu(sim, k=1)[:, :, 1:]
    logits = -jax.nn.log_softmax(logits, axis=-1)
    t = jnp.arange(T)
    return (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2


def hierarchial_contrastive_loss(
    z1: Array, z2: Array, alpha: float = 0.5, temporal_unit: int = 0
) -> Array:
    """Computes the multi-scale hierarchical contrastive loss from TS2Vec (Yue et al., 2022).

    Iteratively applies stride-2 temporal max pooling from finest granularity down to length 1,
    summing weighted instance-wise and temporal contrastive losses at each scale.

    Args:
        z1: Overlapping crop representations from view 1 of shape `(batch_size, crop_len, output_dims)`.
        z2: Overlapping crop representations from view 2 of shape `(batch_size, crop_len, output_dims)`.
        alpha: Balance weight between instance (`alpha`) and temporal (`1 - alpha`) losses.
        temporal_unit: Minimum pooling hierarchy depth at which temporal contrastive loss activates.

    Returns:
        Scalar hierarchical contrastive loss averaged across temporal scales.
    """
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


def _take_per_row(A: Array, idx: Array, num_elem: int) -> Array:
    """Extracts a contiguous slice of static length `num_elem` starting at `idx[i]` per batch row.

    Args:
        A: Input tensor of shape `(batch_size, seq_len, feat_dim)`.
        idx: 1D array of per-row start indices of shape `(batch_size,)`.
        num_elem: Static Python integer slice length.

    Returns:
        Sliced batch tensor of shape `(batch_size, num_elem, feat_dim)`.
    """
    take = lambda row, i: jax.lax.dynamic_slice_in_dim(row, i, num_elem, axis=0)
    return jax.vmap(take)(A, idx)


def _draw_crops(key: PRNGKeyArray, n: int, ts_l: float, lo: float, q: float) -> list:
    """Pre-samples `n` quantized random overlapping crop geometries `(crop_l, a, b)` on host.

    Ensures `a + crop_l + b <= ts_l` and quantizes lengths to multiples of `q` to minimize
    XLA recompilation overhead across training iterations.

    Args:
        key: JAX PRNG key for sampling crop dimensions.
        n: Total number of training steps to pre-sample crops for.
        ts_l: Effective sequence length after truncation to `max_train_length`.
        lo: Minimum overlap crop length (`2 ** (temporal_unit + 1)`).
        q: Quantization step size (`max(1, ts_l // 4)`).

    Returns:
        List of `n` integer 3-tuples `(crop_l, a, b)`.
    """
    k1, k2, k3 = jax.random.split(key, 3)
    l = jax.random.randint(k1, (n,), lo, ts_l + 1)
    a = jax.random.randint(k2, (n,), 0, ts_l - l + 1)
    b = jax.random.randint(k3, (n,), 0, ts_l - l - a + 1)
    l, a, b = (np.asarray(v) for v in jax.device_get((l, a, b)))
    l = np.maximum(lo, l // q * q)  # quantizing down keeps a + l + b <= ts_l
    a, b = a // q * q, b // q * q
    return list(zip(l.tolist(), a.tolist(), b.tolist()))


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
) -> TS2Encoder:
    """Trains a `TS2Encoder` via hierarchical contrastive learning with Stochastic Weight Averaging.

    Args:
        model: Initial `TS2Encoder` module.
        optim: Optax optimizer transformation.
        opt_state: Initial Optax optimizer state.
        train_data: Training dataset array of shape `(num_samples, seq_len, input_dims)`.
        n_epochs: Optional maximum number of training epochs.
        n_iters: Optional maximum number of optimization steps (defaults to `200` if
            `train_data.size <= 100_000` else `600` when both `n_epochs` and `n_iters` are `None`).
        batch_size: Training mini-batch size.
        temporal_unit: Minimum pooling depth for temporal contrastive loss.
        max_train_length: Optional maximum sub-sequence window length during training.
        seed: Integer seed for deterministic dataloader shuffling.
        key: JAX PRNG key for random cropping, masking, and dropout.

    Returns:
        Stochastic Weight Averaged (`swa_model`) `TS2Encoder` instance.
    """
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
    k_crops, k_steps = jax.random.split(key, 2)
    crops = _draw_crops(k_crops, total, ts_l, lo, q)
    step_keys = jax.random.split(k_steps, total)

    @eqx.filter_jit
    def step(
        model: TS2Encoder,
        opt_state: PyTree,
        x: Array,
        key: PRNGKeyArray,
        crop_l: int,
        a: int,
        b: int,
    ) -> tuple[TS2Encoder, PyTree, Array]:  # ints -> static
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
    model: TS2Encoder,
    x: Array,
    mask: str | None = None,
    slicing: Array | slice | None = None,
    encoding_window: str | int | None = "full_series",
    *,
    key: PRNGKeyArray,
) -> Array:
    """Encodes a batch of sequences and applies temporal pooling (`full_series`, fixed window, or `multiscale`).

    Args:
        model: Trained `TS2Encoder` module.
        x: Input sequence batch of shape `(batch_size, seq_len, input_dims)`.
        mask: Optional masking override (`"all_true"` or `"binomial"`).
        slicing: Optional temporal slice applied after pooling.
        encoding_window: Temporal aggregation mode: `"full_series"` max-pools across all
            timesteps to `(batch_size, output_dims)`, an `int` applies sliding window max-pooling,
            `"multiscale"` concatenates dyadic multi-scale max-pooled representations, and `None`
            returns raw per-timestep features.
        key: JAX PRNG key forwarded to `TS2Encoder`.

    Returns:
        Pooled representation tensor.
    """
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
    model: TS2Encoder,
    data: Array,
    mask: str | None = None,
    encoding_window: str | int | None = "full_series",
    causal: bool = False,
    sliding_length: int | None = None,
    sliding_padding: int = 0,
    batch_size: int = 16,
    *,
    key: PRNGKeyArray,
) -> Array:
    """Encodes a dataset into TS2Vec representations using batched and optional sliding-window inference.

    Args:
        model: Trained `TS2Encoder` module.
        data: Input dataset array of shape `(num_samples, seq_len, input_dims)`.
        mask: Optional masking mode override (defaults to `"all_true"` in inference mode).
        encoding_window: Pooling strategy passed to `eval_with_pooling`.
        causal: If `True` during sliding-window inference, omits future right-context padding.
        sliding_length: Optional chunk step length for long-sequence sliding-window encoding.
        sliding_padding: Context padding length prepended/appended around each sliding chunk.
        batch_size: Inference mini-batch size.
        key: JAX PRNG key for inference calls.

    Returns:
        Encoded representation array of shape `(num_samples, output_dims)` (when
        `encoding_window == "full_series"`) or `(num_samples, seq_len, repr_dims)`.
    """
    # assert data.ndim == 3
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

"""Time- and frequency-domain loss functions and JAX/Optax training loop for Diffusion-TS.

Based on the paper:
    Xinyu Yuan and Yan Qiao,
    "Diffusion-TS: Interpretable Diffusion for General Time Series Generation,"
    in *International Conference on Learning Representations (ICLR)*, 2024.
    arXiv: https://arxiv.org/abs/2403.01742

Fourier loss formulation, SNR loss weighting, and EMA training schedule adapted from:
    https://github.com/Y-debug-sys/Diffusion-TS
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray, PyTree
from optax import (
    GradientTransformationExtraArgs,
    adam,
    chain,
    clip_by_global_norm,
    warmup_constant_schedule,
)
from optax import (
    ema as EMA,
)
from optax.contrib import reduce_on_plateau
from tqdm import tqdm

from src.models.utils import make_manager, restore, save
from src.utils import Dataset, Sharding, dataloader

from .diffusion import DiffusionTS


@jax.tree_util.Partial(jax.vmap, in_axes=(None, 0, 0, 0))
def model_forward(model: DiffusionTS, x: Array, t: Array, key: PRNGKeyArray) -> Array:
    """Vectorizes `DiffusionTS` $x_0$-prediction across a mini-batch and sums trend and seasonal parts.

    Args:
        model: `DiffusionTS` Equinox module.
        x: Batched noisy sequences of shape `(batch_size, seq_len, feat_size)`.
        t: Batched integer diffusion timesteps of shape `(batch_size,)`.
        key: Batch of JAX PRNG keys of shape `(batch_size, 2)`.

    Returns:
        Predicted clean sequences $\\hat{x}_0 = \\text{trend} + \\text{season}$ of shape
        `(batch_size, seq_len, feat_size)`.
    """
    trend, season = model(x, t, key=key)  # ty: ignore[invalid-assignment]
    return trend + season


def l1(logits: Array, target: Array) -> Array:
    """Computes element-wise L1 absolute error $|\\hat{x}_0 - x_0|$.

    Args:
        logits: Predicted tensor.
        target: Ground-truth tensor of matching shape.

    Returns:
        Element-wise absolute error array.
    """
    return jnp.abs(logits - target)


def fft_loss(logits: Array, target: Array) -> Array:
    """Computes the frequency-domain L1 loss over real and imaginary FFT components (Yuan & Qiao, 2024).

    Args:
        logits: Predicted single time series of shape `(seq_len, feat_size)`.
        target: Ground-truth single time series of shape `(seq_len, feat_size)`.

    Returns:
        Weighted element-wise spectral L1 loss array of shape `(seq_len, feat_size)`.
    """
    fft1 = jnp.fft.fft(logits.T, norm="forward").T
    fft2 = jnp.fft.fft(target.T, norm="forward").T

    weight = logits.shape[0] ** 0.5 / 5

    return weight * (
        l1(jnp.real(fft1), jnp.real(fft2)) + l1(jnp.imag(fft1), jnp.imag(fft2))
    )


def diffusion_loss(logits: Array, target: Array, t: Array, weight: Array) -> Array:
    """Computes timestep-weighted combined time-domain L1 and Fourier spectral loss.

    Args:
        logits: Predicted clean batch $\\hat{x}_0$ of shape `(batch_size, seq_len, feat_size)`.
        target: Ground-truth batch $x_0$ of shape `(batch_size, seq_len, feat_size)`.
        t: Sampled diffusion timesteps of shape `(batch_size,)`.
        weight: Precomputed per-timestep loss weight array of shape `(timesteps,)`.

    Returns:
        Scalar SNR-weighted mean loss across the batch.
    """
    loss = jax.vmap(l1)(logits, target) + jax.vmap(fft_loss)(logits, target)
    per_sample = jnp.mean(loss, axis=(1, 2))
    sample_weights = jax.lax.stop_gradient(jnp.take(weight, t))
    return jnp.mean(per_sample * sample_weights)


def step(
    model: DiffusionTS, x: Array, grad_acumulate: int, *, key: PRNGKeyArray
) -> Array:
    """Computes the average diffusion loss over `grad_acumulate` micro-batches.

    Args:
        model: `DiffusionTS` model instance.
        x: Stacked micro-batches of shape `(grad_acumulate, batch_size, seq_len, feat_size)`
            (or `(batch_size, seq_len, feat_size)` when `grad_acumulate == 1`).
        grad_acumulate: Number of gradient accumulation micro-batches.
        key: JAX PRNG key for forward diffusion noise and denoising dropout.

    Returns:
        Scalar accumulated diffusion loss.

    Raises:
        ValueError: If `x` does not have shape `(grad_acumulate, batch_size, seq_len, feat_size)`.
    """
    if x.ndim == 3 and grad_acumulate == 1:
        x = x[None, ...]
    if x.ndim != 4 or x.shape[0] != grad_acumulate:
        raise ValueError("Expected one batch per accumulation step")

    loss = jnp.array(0.0)
    for i in range(grad_acumulate):
        batch = x[i]
        key, k1, k2 = jax.random.split(key, 3)
        noise, t = model.q_sample(k1, batch)

        keys = jax.random.split(k2, batch.shape[0])
        logits = model_forward(model, noise, t, keys)

        loss += diffusion_loss(logits, batch, t, model.loss_weight) / grad_acumulate

    return loss


@eqx.filter_jit
def train_step(
    model: DiffusionTS,
    x: Array,
    optim: GradientTransformationExtraArgs,
    opt_state: PyTree,
    grad_acumulate: int,
    *,
    key: PRNGKeyArray,
) -> tuple[DiffusionTS, Array, PyTree]:
    """Executes one JIT-compiled gradient update step for `DiffusionTS`.

    Args:
        model: Current `DiffusionTS` model.
        x: Stacked training micro-batches of shape `(grad_acumulate, batch_size, seq_len, feat_size)`.
        optim: Optax optimizer transformation (expects `value=loss` for plateau scheduling).
        opt_state: Current Optax optimizer state.
        grad_acumulate: Number of micro-batches per optimizer update.
        key: JAX PRNG key for forward diffusion and model dropout.

    Returns:
        A 3-tuple `(model, loss, opt_state)` containing the updated model, scalar loss,
        and updated optimizer state.
    """
    loss, grads = eqx.filter_value_and_grad(step)(model, x, grad_acumulate, key=key)

    updates, opt_state = optim.update(
        grads, opt_state, eqx.filter(model, eqx.is_inexact_array), value=loss
    )

    model = eqx.apply_updates(model, updates)

    return model, loss, opt_state


def train_diffusionTS(
    train_ds: Dataset,
    test_ds: Dataset,
    lr: float,
    total_iterations,
    *,
    seed: int,
    key: PRNGKeyArray,
    **kwargs,
) -> DiffusionTS:
    """Trains a Diffusion-TS model (Yuan & Qiao, 2024) with EMA weights, checkpointing, and sharding.

    Initializes `DiffusionTS`, configures Adam with global gradient norm clipping, linear warmup,
    and Reduce-on-Plateau decay, maintains Exponential Moving Average (EMA) model weights,
    restores/saves Orbax checkpoints, and returns the EMA-averaged model in inference mode.

    Args:
        train_ds: Training `Dataset` containing sequences of shape `(N, seq_len, feat_size)`.
        test_ds: Validation/test `Dataset` (accepted for trainer signature uniformity).
        lr: Initial learning rate prior to warmup.
        total_iterations: Total number of optimizer update iterations.
        seed: Integer random seed for deterministic infinite dataloader shuffling.
        key: JAX PRNG key for model initialization, forward diffusion, and dropout.
        **kwargs: Training configuration dictionary requiring keys:
            - `batch_size` (int): Micro-batch size per accumulation step.
            - `warmup_lr` (float): Peak learning rate reached after warmup.
            - `warmup` (int): Number of linear warmup steps.
            - `min_lr` (float): Minimum learning rate floor for Reduce-on-Plateau.
            - `factor` (float): Plateau decay multiplier.
            - `patience` (int): Plateau patience in steps.
            - `threshold` (float): Relative improvement threshold (`rtol`) for plateau detection.
            - `ema_decay` (float): Exponential moving average decay rate.
            - `dir` (str): Directory path for saving/restoring checkpoints.
            - `every` (int): Checkpoint manager save interval.
            - `keep` (int): Maximum number of checkpoints to retain.
            - `grad_acumulate` (int): Number of micro-batches accumulated per update.
            - `update_interval` (int): Step interval for updating EMA weights and saving checkpoints.
            - Additional model hyperparameters forwarded to `DiffusionTS.__init__`.

    Returns:
        The trained `DiffusionTS` model populated with EMA weights and set to `inference=True`.
    """
    key, subkey = jax.random.split(key)
    shard = Sharding()

    seq_len = train_ds._data.shape[-2]
    feat_size = train_ds._data.shape[-1]

    model = DiffusionTS(seq_len=seq_len, feat_size=feat_size, key=subkey, **kwargs)

    train = dataloader(
        train_ds, batch_size=kwargs["batch_size"], seed=seed, repeat=True, shard=shard
    )
    train_it = iter(train)

    schedule = warmup_constant_schedule(
        init_value=lr, peak_value=kwargs["warmup_lr"], warmup_steps=kwargs["warmup"]
    )

    min_scale = kwargs["min_lr"] / kwargs["warmup_lr"]

    optim = chain(
        clip_by_global_norm(1.0),
        adam(schedule, b1=0.9, b2=0.96),
        reduce_on_plateau(
            factor=kwargs["factor"],
            patience=kwargs["patience"],
            rtol=kwargs["threshold"],
            min_scale=min_scale,
        ),
    )

    ema = EMA(decay=kwargs["ema_decay"])

    params = eqx.filter(model, eqx.is_inexact_array)
    opt_state = optim.init(params)
    ema_state = ema.init(params)

    mgr = make_manager(
        kwargs["dir"],
        kwargs["every"],
        keep=kwargs["keep"],
    )

    state = {
        "models": (model, params),
        "opt": (opt_state, ema_state),
        "key": key,
    }
    (state, start, train_it, meta) = restore(mgr, state, train_it)
    del params

    (model, ema_params) = shard.replicate(state["models"])
    (opt_state, ema_state) = shard.replicate(state["opt"])
    key = shard.replicate(state["key"])

    if start < total_iterations:
        pbar = tqdm(
            range(start, total_iterations),
            total=total_iterations - start,
            desc="training",
        )

        train_loss = []
        for step in pbar:
            x = jnp.stack([next(train_it) for _ in range(kwargs["grad_acumulate"])])
            key, subkey = jax.random.split(key)

            model, loss, opt_state = train_step(
                model, x, optim, opt_state, kwargs["grad_acumulate"], key=subkey
            )

            train_loss.append(loss.item())

            if (step + 1) % kwargs[
                "update_interval"
            ] == 0 or step + 1 == total_iterations:
                ema_params, ema_state = ema.update(
                    eqx.filter(model, eqx.is_inexact_array), ema_state
                )
                save(
                    mgr,
                    step + 1,
                    (model, ema_params),  # ty: ignore[invalid-argument-type]
                    (opt_state, ema_state),
                    key,
                    train_it,
                    **meta,
                )

                pbar.set_postfix({"loss": jnp.mean(jnp.array(train_loss))})

                train_loss = []

    if not meta.get("done", False):
        meta["done"] = True
        save(
            mgr,
            total_iterations + 1,
            (model, ema_params),  # ty: ignore[invalid-argument-type]
            (opt_state, ema_state),
            key,
            train_it,
            force=True,
            **meta,
        )
    mgr.wait_until_finished()

    _, static = eqx.partition(model, eqx.is_inexact_array)

    model = eqx.combine(ema_params, static)

    return eqx.nn.inference_mode(model, True)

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
    trend, season = model(x, t, key=key)
    return trend + season


def l1(logits: Array, target: Array) -> Array:
    return jnp.abs(logits - target)


def fft_loss(logits: Array, target: Array) -> Array:
    fft1 = jnp.fft.fft(logits.T, norm="forward").T
    fft2 = jnp.fft.fft(target.T, norm="forward").T

    weight = logits.shape[0] ** 0.5 / 5

    return weight * (
        l1(jnp.real(fft1), jnp.real(fft2)) + l1(jnp.imag(fft1), jnp.imag(fft2))
    )


def diffusion_loss(logits: Array, target: Array, t: Array, weight: Array):
    loss = jax.vmap(l1)(logits, target) + jax.vmap(fft_loss)(logits, target)
    per_sample = jnp.mean(loss, axis=(1, 2))
    sample_weights = jax.lax.stop_gradient(jnp.take(weight, t))
    return jnp.mean(per_sample * sample_weights)


def step(
    model: DiffusionTS, x: Array, grad_acumulate: int, *, key: PRNGKeyArray
) -> Array:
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
):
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

            if (
                (step + 1) % kwargs["update_interval"] == 0
                or step + 1 == total_iterations
            ):
                ema_params, ema_state = ema.update(
                    eqx.filter(model, eqx.is_inexact_array), ema_state
                )
                save(
                    mgr,
                    step + 1,
                    (model, ema_params),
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
            (model, ema_params),
            (opt_state,ema_state),
            key,
            train_it,
            force=True,
            **meta,
        )
    mgr.wait_until_finished()

    _, static = eqx.partition(model, eqx.is_inexact_array)

    model = eqx.combine(ema_params, static)

    return eqx.nn.inference_mode(model, True)

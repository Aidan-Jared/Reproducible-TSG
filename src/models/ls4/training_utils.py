import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray, PyTree
from optax import GradientTransformationExtraArgs, chain
from optax import ema as EMA
from optax.contrib import reduce_on_plateau
from tqdm import tqdm

from models.ls4.ls4 import LS4
from src.models.utils import make_manager, restore, save
from src.utils import Sharding
from src.utils.data import Dataset, dataloader

from .kernel import optim as custom_adam


def kld_gaus(
    mean_1: Array,
    std_1: Array,
    mean_2: Array,
    std_2: Array,
    sum: bool = False,
    eps: float = 1e-12,
) -> Array:
    kld_element = (
        2 * jnp.log(std_2 + eps)
        - 2 * jnp.log(std_1 + eps)
        + (std_1**2 + (mean_1 - mean_2) ** 2) / std_2**2
        - 1
    )

    if sum:
        loss = 0.5 * jnp.sum(kld_element.flatten(), 1)
    else:
        loss = 0.5 * jnp.mean(kld_element.flatten(), 1)

    return loss


def nll_gauss(
    mean: Array, std: Array, x: Array, sum: bool = False, eps: float = 1e-12
) -> Array:
    nll = (
        jnp.log(std + eps) + jnp.log(2 * jnp.pi) / 2 + ((x - mean) ** 2) / (2 * std**2)
    )

    if sum:
        loss = jnp.sum(nll.sum(1), -1)
    else:
        loss = jnp.mean(nll.sum(1), -1)

    return loss


@jax.tree_util.Partial(jax.vmap, in_axes=(None, 0, 0))
def model_forward(model: LS4, x: Array, key: PRNGKeyArray):
    return model(x, key=key)


def loss_step(model: LS4, x: Array, *, key: PRNGKeyArray):
    keys = jax.random.split(key, x.shape[0])

    z_post_mean, z_post_std, dec_mean, dec_std, z_prior_mean, z_prior_std = (
        model_forward(model, x, keys)
    )

    loss = kld_gaus(z_post_mean, z_post_std, z_prior_mean, z_prior_std) + nll_gauss(
        dec_mean, dec_std, x
    )

    return jnp.mean(loss)


@eqx.filter_jit
def step(
    model: LS4,
    x: Array,
    optim: GradientTransformationExtraArgs,
    opt_state: PyTree,
    *,
    key: PRNGKeyArray,
):
    loss, grads = eqx.filter_value_and_grad(loss_step)(model, x, key=key)

    updates, opt_state = optim.update(
        grads, opt_state, eqx.filter(model, eqx.is_inexact_array), value=loss
    )

    model = eqx.apply_updates(model, updates)

    return model, loss, opt_state


def train_ls4(
    train_ds: Dataset,
    test_ds: Dataset,
    lr: float,
    epochs: int,
    *,
    seed: int,
    key: PRNGKeyArray,
    **kwargs,
) -> LS4:

    shard = Sharding()
    train = dataloader(
        train_ds, batch_size=kwargs["batch_size"], seed=seed, shard=shard
    )

    in_channels = train_ds._data.shape[1]
    z_dim = train_ds._data.shape[-1]
    key, subkey = jax.random.split(key)
    model = eqx.nn.inference_mode(LS4(key=subkey, **kwargs), False)

    optim = chain(
        custom_adam(
            lr,
            kwargs["weight_decay"],
        ),
        reduce_on_plateau(
            factor=kwargs["factor"],
            patience=kwargs["patience"],
            rtol=kwargs["threshold"],
            min_scale=kwargs["min_scale"],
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

    state = {"models": (model, params), "opt": (opt_state, ema_state), "key": key}

    (state, start, train_it, meta) = restore(mgr, state, iter(train))
    del params

    (model, ema_params) = shard.replicate(state["models"])
    (opt_state, ema_state) = shard.replicate(state["opt"])
    key = shard.replicate(state["key"])

    if start < epochs:
        pbar = tqdm(
            range(start, epochs),
            total=epochs - start,
            desc="training",
        )

        train_loss = []
        train_it = iter(train)

        for step in pbar:
            while True:
                try:
                    x = next(train_it)
                    key, subkey = jax.random.split(key)
                    model, loss, opt_state = step(
                        model, x, optim, opt_state, key=subkey
                    )
                    train_loss.append(loss)

                    if (step + 1) % kwargs[
                        "update_interval"
                    ] == 0 or step + 1 == epochs:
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
                except StopIteration:
                    break
    if not meta.get("done", False):
        meta["done"] = True
        save(
            mgr,
            epochs + 1,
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

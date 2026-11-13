import os
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray, PyTree
from optax import GradientTransformationExtraArgs, adam, chain, contrib
from tqdm import tqdm

from src.models.utils import make_manager, restore, save
from src.utils import Dataset, Sharding, dataloader

sys.path.insert(0, os.getcwd())

from .timeVAE import TimeVAE


def reconstruction_loss(X: Array, X_syn: Array):
    err = jnp.sum(jnp.pow(X - X_syn, 2))
    x_r = jnp.mean(X, axis=2)
    x_r_syn = jnp.mean(X_syn, axis=2)
    return err + jnp.sum(jnp.pow(x_r - x_r_syn, 2))


def kl_loss(z_mean: Array, z_log_var: Array):
    kl = -0.5 * (1 + z_log_var - jnp.square(z_mean) - jnp.exp(z_log_var))
    return jnp.sum(jnp.sum(kl, axis=1))


def loss(X: Array, X_syn: Array, z_mean: Array, z_log_var: Array, r_wt: float = 3.0):
    rec = reconstruction_loss(X, X_syn)
    kl = kl_loss(z_mean, z_log_var)
    return r_wt * rec + kl


@jax.tree_util.Partial(jax.vmap, in_axes=(None, 0, 0))
def model_forward(model: TimeVAE, x: Array, key: PRNGKeyArray):
    return model(x, key=key)


@jax.tree_util.Partial(eqx.filter_jit)
def _step(model, x, keys, r_wt=3.0):
    x_syn, z_mean, z_log_var = model_forward(model, x, keys)
    return loss(x, x_syn, z_mean, z_log_var, r_wt)


@jax.tree_util.Partial(eqx.filter_jit)
def train_step(
    model: TimeVAE,
    x: Array,
    optim: GradientTransformationExtraArgs,
    opt_state: PyTree,
    key: PRNGKeyArray,
    r_wt: float = 3.0,
):
    keys = jax.random.split(key, x.shape[0])

    loss, grads = eqx.filter_value_and_grad(_step)(model, x, keys, r_wt)
    updates, opt_state = optim.update(
        grads, opt_state, eqx.filter(model, eqx.is_inexact_array), value=loss
    )
    return eqx.apply_updates(model, updates), loss, opt_state


def train_TimeVAE(
    train_ds: Dataset,
    test_ds: Dataset,
    lr: float,
    epochs: int,
    # print_every: int = 100,
    *,
    seed: int,
    key: PRNGKeyArray,
    **kwargs,
):
    key, subkey = jax.random.split(key)
    seq_len = train_ds._data.shape[-2]
    feat_dim = train_ds._data.shape[-1]
    model = TimeVAE(
        in_channels=seq_len,
        latent_dim=kwargs["latent_dim"],
        feat_dim=feat_dim,
        hidden_sizes=kwargs["hidden_layer_sizes"],
        key=subkey,
    )
    # model = eqx.nn.inference_mode(model, False)

    steps_per_epoch = train_ds._data.shape[0] // kwargs["batch_size"]

    train = dataloader(train_ds, batch_size=kwargs["batch_size"], seed=seed)
    test = dataloader(test_ds, batch_size=kwargs["batch_size"], seed=seed)
    train_it = iter(train)

    optim = chain(
        adam(lr, b1=0.9, b2=0.999, eps=1e-7),
        contrib.reduce_on_plateau(
            patience=30, factor=0.5, accumulation_size=steps_per_epoch
        ),
    )

    opt_state = optim.init(eqx.filter(model, eqx.is_inexact_array))

    mgr = make_manager(kwargs["dir"], kwargs["every"], kwargs["keep"])
    state = {
        "models": model,
        "opt": opt_state,
        "key": key,
    }

    (state, start, train_it, meta) = restore(mgr, state, train_it)

    shard = Sharding()
    model = shard.replicate(state["models"])
    opt_state = shard.replicate(state["opt"])
    key = shard.replicate(state["key"])
    if not "r_wt" in meta:
        meta["r_wt"] = kwargs["r_wt"]
    r_wt = meta["r_wt"]

    if start < epochs:
        pbar = tqdm(range(start, epochs), total=epochs - start, desc="embedding")
        for step in pbar:
            train_loss = []
            train_it = iter(train)
            while True:
                try:
                    x = next(train_it)
                    key, subkey = jax.random.split(key)
                    model, loss, opt_state = train_step(
                        model, x, optim, opt_state, subkey, r_wt
                    )
                    train_loss.append(loss)

                except StopIteration:
                    break
            save(mgr, step + 1, model, opt_state, key, train_it, **meta)
            test_loss = []
            for x_test in test:
                key, *keys = jax.random.split(key, x_test.shape[0] + 1)
                keys = jnp.stack(keys)
                test_loss.append(_step(model, x_test, keys, r_wt))

            pbar.set_postfix(
                {
                    "train_loss": jnp.mean(jnp.array(train_loss)),
                    "test loss": jnp.mean(jnp.array(test_loss)),
                }
            )
    if not meta.get("done", False):
        meta["done"] = True
        save(
            mgr, epochs + 1, model, opt_state, key, train_it,
            force=True, **meta,
        )
    mgr.wait_until_finished()
    return eqx.nn.inference_mode(model, True)

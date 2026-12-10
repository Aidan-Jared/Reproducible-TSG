import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray, PyTree
from optax import GradientTransformationExtraArgs, adam
from optax.schedules import exponential_decay
from tqdm import tqdm

from src.models.utils import make_manager, restore, save
from src.utils import Sharding
from src.utils.data import Dataset, dataloader

from .fourierflow import FourierFlow, fit_normalizer


@jax.tree_util.Partial(jax.vmap, in_axes=(None, 0))
def model_forward(
    model: FourierFlow, x: Array
) -> tuple[Array, Array, Array] | Array | None:
    return model(x)


def loss(log_pz: Array, log_jacob: Array) -> Array:
    return (-log_pz - log_jacob).mean()


@eqx.filter_value_and_grad
def loss_step(model: FourierFlow, x: Array):
    _, log_pz, log_jacob = model_forward(model, x)
    return loss(log_pz, log_jacob)


@eqx.filter_jit
def train_step(
    model: FourierFlow,
    x: Array,
    optim: GradientTransformationExtraArgs,
    opt_state: PyTree,
) -> tuple[FourierFlow, Array, PyTree]:
    loss, grads = loss_step(model, x)

    updates, opt_state = optim.update(
        grads, opt_state, eqx.filter(model, eqx.is_inexact_array), value=loss
    )

    return eqx.apply_updates(model, updates), loss, opt_state


def train_fourierflow(
    train_ds: Dataset,
    test_ds: Dataset,
    lr: float,
    epochs: int,
    *,
    seed: int,
    key: PRNGKeyArray,
    **kwargs,
):
    key, subkey = jax.random.split(key)
    shard = Sharding()
    model = eqx.nn.inference_mode(
        FourierFlow(
            fft_size=train_ds.seq_length,  # ty: ignore[invalid-argument-type]
            in_size=train_ds.seq_length // 2,  # ty: ignore[unsupported-operator]
            channels=train_ds._data.shape[-1],
            n_flows=kwargs["n_flows"],
            hidden=kwargs["hidden"],
            FFT=kwargs["FFT"],
            layer=kwargs["layer"],
            key=subkey,
        ),
        False,
    )
    model = fit_normalizer(model, train_ds._data)
    train = dataloader(
        train_ds, batch_size=kwargs["batch_size"], seed=seed, shard=shard
    )
    # test = dataloader(test_ds, batch_size=kwargs["batch_size"], seed=seed)
    train_it = iter(train)

    schedule = exponential_decay(
        init_value=lr,
        decay_rate=kwargs["decay_rate"],
        transition_steps=epochs * (train_ds._data.shape[0] * kwargs["batch_size"]),
    )

    optim = adam(schedule)

    opt_state = optim.init(eqx.filter(model, eqx.is_inexact_array))

    mgr = make_manager(kwargs["dir"], kwargs["every"], kwargs["keep"])
    state = {
        "models": model,
        "opt": opt_state,
        "key": key,
    }

    (state, start, train_it, meta) = restore(mgr, state, train_it)

    model = shard.replicate(state["models"])
    opt_state = shard.replicate(state["opt"])
    key = shard.replicate(state["key"])

    if start < epochs:
        pbar = tqdm(range(start, epochs), total=epochs - start, desc="training")
        for step in pbar:
            train_it = iter(train)
            losses = []
            while True:
                try:
                    x = next(train_it)
                    model, loss, opt_state = train_step(model, x, optim, opt_state)
                    losses.append(loss)
                except StopIteration:
                    break
            save(
                mgr,
                step + 1,
                model,
                opt_state,
                key,
                train_it,
                **meta,
            )
            pbar.set_postfix({"loss": jnp.mean(jnp.array(losses))})

    if not meta.get("done", False):
        meta["done"] = True
        save(
            mgr,
            epochs + 1,
            model,
            opt_state,
            key,
            train_it,
            force=True,
            **meta,
        )
    mgr.wait_until_finished()

    return eqx.nn.inference_mode(model, True)

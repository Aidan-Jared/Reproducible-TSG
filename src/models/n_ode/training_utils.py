import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray, PyTree
from optax import (
    GradientTransformationExtraArgs,
    adamax,
    chain,
    linear_schedule,
    scale_by_schedule,
)
from tqdm import tqdm

from src.models.utils import make_manager, restore, save
from utils import Dataset, Sharding, dataloader

from .model import LatentODE


def gaussian_log_prob(
    mu_2d: Array, data_2d: Array, obsr_std: Array, mask: Array | None = None
) -> Array:
    if mask is None:
        n_data = mu_2d.shape[-1]
        log_prob = jax.scipy.stats.norm.logpdf(data_2d, loc=mu_2d, scale=obsr_std).sum(
            1
        )
    else:
        n_data = mask.sum(2)
        log_prob = (
            jax.scipy.stats.norm.logpdf(data_2d, loc=mu_2d, scale=obsr_std).sum(1)
            * mask
        )
    return log_prob / jnp.maximum(n_data, 1.0)


def mask_gaussian_log_density(
    mu: Array,
    data: Array,
    observ_std: Array,
    n_traj_samples: int,
    n_traj: int,
    mask: Array | None = None,
) -> Array:
    if mask is None:
        res = gaussian_log_prob(mu, data, observ_std)
        res = res.reshape(n_traj_samples, n_traj).transpose(0, 1)
    else:
        res = gaussian_log_prob(mu, data, observ_std, mask=mask).mean(-1)
        res = res.transpose(1, 0)
    return res


def gaussian_likelihood(
    truth: Array,
    pred_y: Array,
    obsrv_std: Array,
    n_traj_samples: int,
    n_traj: int,
    mask: None | Array = None,
):

    log_density_data = mask_gaussian_log_density(
        pred_y, truth, obsrv_std, n_traj_samples, n_traj, mask
    )

    return jnp.permute_dims(log_density_data, (1, 0)).mean(1)


def mean_sq_error(truth: Array, pred_y: Array, mask: Array | None = None):
    if mask is None:
        res = jnp.mean((truth - pred_y) ** 2)
    else:
        res = jnp.mean((truth - pred_y) ** 2) * mask
    return res.mean()


def elbo_single(
    pred: Array, truth: Array, mu: Array, std: Array, obsrv_std: Array, kl_coef: Array
):
    ll = jax.scipy.stats.norm.logpdf(truth, pred, obsrv_std).mean((-1, -2))
    kl = 0.5 * (std**2 + mu**2 - 1 - 2 * jnp.log(std + 1e-8)).mean()
    return -jax.nn.logsumexp(ll - kl * kl_coef)


@eqx.filter_jit
def loss_step(
    model: LatentODE,
    truth: Array,
    n_traj_samples: int,
    obsrv_std: Array,
    kl_coef: Array,
    *,
    key: PRNGKeyArray,
):
    time_steps = jnp.arange(0, truth.shape[1], dtype=jnp.float32) / truth.shape[1]

    key, subkey = jax.random.split(key)

    keys = jax.random.split(subkey, truth.shape[0])
    fwd = jax.vmap(
        lambda x, k: model.get_reconstruction(
            time_steps, x, time_steps, n_traj_samples=n_traj_samples, key=k
        )
    )
    pred, mu, std, _ = fwd(truth, keys)
    loss = jax.vmap(elbo_single, in_axes=(0, 0, 0, 0, None, None))(
        pred, truth, mu, std, obsrv_std, kl_coef
    )
    return loss.mean()


@eqx.filter_jit
def train_step(
    model: LatentODE,
    truth: Array,
    optim: GradientTransformationExtraArgs,
    opt_state: PyTree,
    n_traj_samples: int,
    obsrv_std: Array,
    kl_coef: Array,
    *,
    key: PRNGKeyArray,
):
    loss, grads = eqx.filter_value_and_grad(loss_step)(
        model, truth, n_traj_samples, obsrv_std, kl_coef, key=key
    )
    updates, opt_state = optim.update(
        grads, opt_state, eqx.filter(model, eqx.is_inexact_array)
    )

    model = eqx.apply_updates(model, updates)

    return model, opt_state, loss


def train_node(
    train_ds: Dataset,
    test_ds: Dataset,
    total_iterations: int,
    *,
    seed: int,
    key: PRNGKeyArray,
    **kwargs,
):
    shard = Sharding()

    train = dataloader(
        train_ds,
        batch_size=kwargs["batch_size"],
        seed=seed,
        shard=shard,
    )

    test = dataloader(
        test_ds,
        batch_size=kwargs["batch_size"],
        seed=seed,
        shard=shard,
    )

    train_it = iter(train)

    subkey, key = jax.random.split(key)

    input_dim = train_ds._data[0].shape[-1]

    model = LatentODE(
        input_dim=input_dim,
        latent_dim=input_dim,
        n_rec_dims=input_dim * 2,
        enc_input_dims=input_dim * 2,
        **kwargs,
        key=subkey,
    )
    schedule = linear_schedule(kwargs["lr"], kwargs["lr"] / 10, 100)
    optim = chain(adamax(kwargs["lr"]), scale_by_schedule(schedule))

    opt_state = optim.init(eqx.filter(model, eqx.is_inexact_array))

    mgr = make_manager(kwargs["dir"], kwargs["every"], kwargs["keep"])

    state = {"models": model, "opt": opt_state, "key": key}

    (state, start, train_it, meta) = restore(mgr, state, train_it)

    model = shard.replicate(state["models"])
    opt_state = shard.replicate(state["opt"])
    key = shard.replicate(state["key"])

    if start < total_iterations:
        pbar = tqdm(
            range(start, total_iterations),
            total=total_iterations - start,
            desc="training",
        )
        for step in pbar:
            train_loss = []
            test_loss = []

            if step < kwargs["kl_wait"]:
                kl_coef = jnp.array([0.0])
            else:
                kl_coef = kwargs["kl_max"] * jnp.array(
                    [0.01 ** (step - kwargs["kl_wait"])]
                )
            train_it = iter(train)

            while True:
                try:
                    x = next(train_it)
                    key, subkey = jax.random.split(key)
                    model, opt_state, loss = train_step(
                        model,
                        x,
                        optim,
                        opt_state,
                        kwargs["n_traj_samples"],
                        kwargs["obsrv_std"],
                        kl_coef,
                        key=subkey,
                    )

                    train_loss.append(loss)
                except StopIteration:
                    break

            save(mgr, step + 1, model, opt_state, key, train_it, **meta)
            for x_test in test:
                key, subkey = jax.random.split(key)
                loss = loss_step(
                    model,
                    x_test,
                    kwargs["n_traj_samples"],
                    kwargs["obsrv_std"],
                    kl_coef,
                    key=subkey,
                )
                test_loss.append(loss)

            pbar.set_postfix(
                {
                    "train loss": jnp.mean(jnp.array(train_loss)),
                    "test loss": jnp.mean(jnp.array(test_loss)),
                }
            )
    if not meta.get("done", False):
        meta["done"] = True
        save(
            mgr,
            total_iterations + 1,
            model,
            opt_state,
            key,
            train_it,
            force=True,
            **meta,
        )
        mgr.wait_until_finished()
    return model

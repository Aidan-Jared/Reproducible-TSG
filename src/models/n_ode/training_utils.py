import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray, PyTree
from optax import (
    GradientTransformationExtraArgs,
    adamax,
    chain,
    kl_divergence,
    linear_schedule,
    scale_by_schedule,
)
from tqdm import tqdm

from src.models.utils import make_manager, restore, save
from utils import Dataset, Sharding, dataloader

from .model import LatentODE


@jax.tree_util.Partial(jax.vmap, in_axes=(None, None, 0, 0))
def model_forward(
    model: LatentODE,
    time_steps: Array,
    truth: Array,
    n_traj_samples: int,
    key: PRNGKeyArray,
) -> tuple[Array, Array, Array, Array]:
    return model.get_reconstruction(
        time_steps, truth, time_steps, n_traj_samples=n_traj_samples, mask=None, key=key
    )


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


def loss_fn(
    truth: Array,
    pred_y: Array,
    first_point_mu: Array,
    first_point_std: Array,
    obsrv_std: Array,
    kl_coef: Array,  # has a warm up so is an array to allow for jitting
    mask: Array | None = None,
    *,
    key: PRNGKeyArray,
):
    truth_rep = truth.repeat(jnp.array([pred_y.shape[0], 1, 1, 1]))

    if mask is not None:
        mask = mask.repeat(jnp.array([pred_y.shape[0], 1, 1, 1]))
    n_traj_samples, n_traj, n_timepoints, n_dim = truth.shape
    pred_y_e = jnp.expand_dims(pred_y, 0)
    truth_e = jnp.expand_dims(truth_rep, 0)
    pred_y_flat = pred_y_e.reshape(n_traj_samples * n_traj, n_timepoints * n_dim)
    truth_flat = truth_e.reshape(n_traj_samples * n_traj, n_timepoints * n_dim)

    k1, k2 = jax.random.split(key)

    fp_dist = (
        jax.random.normal(k1, first_point_mu.shape) + first_point_mu
    ) * first_point_std

    kl = jnp.mean(kl_divergence(fp_dist, jax.random.normal(k2)), (1, 2)) * kl_coef

    rec_likelihood = gaussian_likelihood(
        truth_flat, pred_y_flat, obsrv_std, n_traj_samples, n_traj, mask
    )

    # mse = mean_sq_error(truth_flat, pred_y_flat, mask=mask)

    loss = -jnp.log(jnp.sum(jnp.exp(rec_likelihood - kl), 0))

    return jnp.mean(loss)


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
    time_steps = jnp.arange(0, truth.shape[1], dtype=jnp.float32)

    key, subkey = jax.random.split(key)

    keys = jax.random.split(subkey, truth.shape[0])

    pred_y, first_point_mu, first_point_std, first_point_enc = model_forward(
        model, truth, time_steps, n_traj_samples, keys
    )
    loss = loss_fn(
        truth, pred_y, first_point_mu, first_point_std, obsrv_std, kl_coef, key=key
    )

    return loss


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

    n_batches = train_ds._data // kwargs["batch_size"]
    epochs = total_iterations * n_batches

    train_it = iter(train)

    subkey, key = jax.random.split(key)

    model = LatentODE(**kwargs, key=subkey)
    schedule = linear_schedule(kwargs["lr"], kwargs["lr"] / 10, 100)
    optim = chain(adamax(kwargs["lr"]), scale_by_schedule(schedule))

    opt_state = optim.init(eqx.filter(model, eqx.is_inexact_array))

    mgr = make_manager(kwargs["dir"], kwargs["every"], kwargs["keep"])

    state = {"models": model, "opt": opt_state, "key": key}

    (state, start, train_it, meta) = restore(mgr, state, train_it)

    model = shard.replicate(state["models"])
    opt_state = shard.replicate(state["opt"])
    key = shard.replicate(state["key"])

    if not "kl_coef" in meta:
        meta["kl_coef"] = kwargs["kl_coef"]
        meta["kl_warmup"] = 1
    kl_coef = jnp.array(meta["kl_coef"])

    if start < epochs:
        pbar = tqdm(range(start, epochs), total=epochs - start, desc="training")
        for step in pbar:
            train_loss = []
            test_loss = []

            train_it = iter(train)

            while True:
                try:
                    kl_warmup = meta["kl_warmup"]
                    x = next(train_it)
                    if step * (kl_warmup) // n_batches < kwargs["kl_wait"]:
                        kl_coef = jnp.array([0.0])
                    else:
                        kl_coef = jnp.array(
                            [
                                0.01
                                ** (step * (kl_warmup) // n_batches - kwargs["kl_wait"])
                            ]
                        )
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

                    meta["kl_warmup"] += 1

                    train_loss.append(loss)
                except StopIteration:
                    break

            save(mgr, step + 1, model, opt_state, key, train_it, **meta)
            for x_test in test:
                key, subkey = jax.random.split(key, x_test.shape[0] + 1)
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
            epochs + 1,
            model,
            opt_state,
            key,
            train_it,
            force=True,
            **meta,
        )
        mgr.wait_until_finished()
    return model

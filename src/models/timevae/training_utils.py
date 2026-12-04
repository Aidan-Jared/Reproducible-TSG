"""ELBO loss functions and JAX/Optax training loop for TimeVAE.

Based on the paper:
    Abhyuday Desai, Cynthia Freeman, Zuhui Wang, and Ian Beaver,
    "TimeVAE: A Variational Auto-Encoder for Multivariate Time Series Generation,"
    arXiv:2111.08095, 2021.
    arXiv: https://arxiv.org/abs/2111.08095

Loss formulation and training hyperparameters adapted from the official implementation:
    https://github.com/abudesai/timeVAE
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray, PyTree
from optax import GradientTransformationExtraArgs, adam, chain, contrib
from tqdm import tqdm

from src.models.utils import make_manager, restore, save
from src.utils import Dataset, Sharding, dataloader

from .timeVAE import TimeVAE


def reconstruction_loss(X: Array, X_syn: Array) -> Array:
    """Computes the TimeVAE reconstruction loss combining element-wise and feature-mean SSE.

    Sums the squared error across all time steps and features plus the squared error of
    the feature-averaged temporal profile (`axis=2`), matching the reference TimeVAE loss.

    Args:
        X: Batch of ground-truth time series of shape `(batch_size, seq_len, feat_dim)`.
        X_syn: Batch of reconstructed time series of shape `(batch_size, seq_len, feat_dim)`.

    Returns:
        Scalar summed reconstruction error across the batch.
    """
    err = jnp.sum(jnp.pow(X - X_syn, 2))
    x_r = jnp.mean(X, axis=2)
    x_r_syn = jnp.mean(X_syn, axis=2)
    return err + jnp.sum(jnp.pow(x_r - x_r_syn, 2))


def kl_loss(z_mean: Array, z_log_var: Array) -> Array:
    """Computes the analytical KL divergence between the diagonal Gaussian posterior and $\\mathcal{N}(0, I)$.

    Args:
        z_mean: Batch of posterior means of shape `(batch_size, latent_dim)`.
        z_log_var: Batch of posterior log-variances of shape `(batch_size, latent_dim)`.

    Returns:
        Scalar summed KL divergence across all latent dimensions and batch elements.
    """
    kl = -0.5 * (1 + z_log_var - jnp.square(z_mean) - jnp.exp(z_log_var))
    return jnp.sum(jnp.sum(kl, axis=1))


def loss(
    X: Array, X_syn: Array, z_mean: Array, z_log_var: Array, r_wt: float = 3.0
) -> Array:
    """Computes the weighted negative ELBO objective for TimeVAE.

    Args:
        X: Ground-truth input batch of shape `(batch_size, seq_len, feat_dim)`.
        X_syn: Reconstructed batch of shape `(batch_size, seq_len, feat_dim)`.
        z_mean: Posterior means of shape `(batch_size, latent_dim)`.
        z_log_var: Posterior log-variances of shape `(batch_size, latent_dim)`.
        r_wt: Weighting factor applied to the reconstruction loss term (defaults to `3.0`).

    Returns:
        Scalar total loss `r_wt * reconstruction_loss + kl_loss`.
    """
    rec = reconstruction_loss(X, X_syn)
    kl = kl_loss(z_mean, z_log_var)
    return r_wt * rec + kl


@jax.tree_util.Partial(jax.vmap, in_axes=(None, 0, 0))
def model_forward(
    model: TimeVAE, x: Array, key: PRNGKeyArray
) -> tuple[Array, Array, Array] | Array:
    """Vectorizes a single-example `TimeVAE` forward pass over a mini-batch.

    Args:
        model: `TimeVAE` Equinox module.
        x: Batched inputs of shape `(batch_size, ...)`.
        key: Batch of JAX PRNG keys of shape `(batch_size, 2)`.

    Returns:
        Batched model outputs (`(x_syn, z_mean, z_log_var)` in training mode, or `x_syn`
        in inference mode).
    """
    return model(x, key=key)


@jax.tree_util.Partial(eqx.filter_jit)
def _step(model, x, keys, r_wt=3.0) -> Array:
    """Evaluates the JIT-compiled TimeVAE batch loss for forward/validation passes.

    Args:
        model: `TimeVAE` instance.
        x: Input mini-batch of shape `(batch_size, seq_len, feat_dim)`.
        keys: Per-sample JAX PRNG keys of shape `(batch_size, 2)`.
        r_wt: Reconstruction loss weight multiplier.

    Returns:
        Scalar weighted ELBO loss for the batch.
    """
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
) -> tuple[PyTree, Array, PyTree]:
    """Executes one JIT-compiled gradient descent step for TimeVAE.

    Args:
        model: Current `TimeVAE` model.
        x: Input mini-batch of shape `(batch_size, seq_len, feat_dim)`.
        optim: Optax optimizer transformation (expects `value=loss` for plateau scheduling).
        opt_state: Current Optax optimizer state.
        key: JAX PRNG key split across the mini-batch for latent sampling.
        r_wt: Reconstruction loss weight multiplier.

    Returns:
        A 3-tuple `(model, loss, opt_state)` containing the updated model, scalar batch loss,
        and updated optimizer state.
    """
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
    *,
    seed: int,
    key: PRNGKeyArray,
    **kwargs,
) -> TimeVAE:
    """Trains a TimeVAE model (Desai et al., 2021) with checkpointing and multi-device sharding.

    Initializes a convolutional `TimeVAE`, configures Adam with Reduce-on-Plateau learning
    rate decay, restores from any existing Orbax checkpoint, trains across `epochs` while
    logging train/test ELBO losses, and returns the model set to inference mode.

    Args:
        train_ds: Training `Dataset` containing sequences of shape `(N, seq_len, feat_dim)`.
        test_ds: Validation/test `Dataset` evaluated at the end of each epoch.
        lr: Initial Adam learning rate.
        epochs: Total number of training epochs.
        seed: Integer random seed for deterministic data loader shuffling.
        key: JAX PRNG key for model initialization and latent sampling.
        **kwargs: Training configuration dictionary requiring keys:
            - `latent_dim` (int): Dimensionality of the VAE latent space.
            - `hidden_layer_sizes` (list[int] | None): Channel widths for encoder/decoder blocks.
            - `batch_size` (int): Mini-batch size for training and evaluation.
            - `dir` (str): Directory path for saving/restoring checkpoints.
            - `every` (int): Checkpoint save frequency in epochs.
            - `keep` (int): Maximum number of checkpoints to retain.
            - `r_wt` (float): Weighting factor for the reconstruction loss term.

    Returns:
        The trained `TimeVAE` module set to inference mode (`inference=True`).
    """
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

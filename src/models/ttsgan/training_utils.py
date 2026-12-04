"""JAX/Equinox implementation of TTS-GAN (Transformer-based Time-Series GAN).

Based on the paper:
    Xiaomin Li, Vangelis Metsis, Huangyingrui Wang, and Anne Hee Hiong Ngu,
    "TTS-GAN: A Transformer-based Time-Series Generative Adversarial Network,"
    in *Artificial Intelligence in Medicine (AIME)*, pp. 133–143, 2022.
    arXiv: https://arxiv.org/abs/2202.02691

Adapted from the official PyTorch implementation:
    https://github.com/imics-lab/tts-gan
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray, PyTree
from optax import (
    GradientTransformationExtraArgs,
    adam,
    adamw,
    chain,
    clip_by_global_norm,
    sigmoid_binary_cross_entropy,
)
from optax.schedules import linear_schedule
from tqdm import tqdm

from src.models.utils import make_manager, restore, save
from src.utils import Dataset, Sharding, dataloader

from .TTSGAN import Discriminator, Generator


@jax.tree_util.Partial(jax.vmap, in_axes=(None, 0, 0))
def forward(model: Generator | Discriminator, x: Array, key: PRNGKeyArray) -> Array:
    """Vectorizes a single-example `Generator` or `Discriminator` forward pass over a batch.

    Args:
        model: Equinox `Generator` or `Discriminator` instance.
        x: Batched input tensor of shape `(batch_size, ...)`.
        key: Batch of JAX PRNG keys of shape `(batch_size, 2)`.

    Returns:
        Batched model outputs of shape `(batch_size, ...)`.
    """
    return model(x, key=key)


def hinge_loss(real_val: Array, fake_val: Array) -> Array:
    """Computes the hinge adversarial loss for the discriminator.

    Args:
        real_val: Discriminator logits on real samples.
        fake_val: Discriminator logits on generated samples.

    Returns:
        Scalar discriminator hinge loss.
    """
    return jnp.mean(jax.nn.relu(1.0 - real_val) + jnp.mean(jax.nn.relu(1.0 + fake_val)))


def standard_loss_disc(real_val: Array, fake_val: Array) -> Array:
    """Computes binary cross-entropy discriminator loss with one-sided label smoothing (0.9 / 0.1).

    Args:
        real_val: Discriminator logits on real samples.
        fake_val: Discriminator logits on generated samples.

    Returns:
        Scalar binary cross-entropy discriminator loss.
    """
    return jnp.mean(
        sigmoid_binary_cross_entropy(real_val, jnp.full_like(real_val, 0.9))
    ) + jnp.mean(sigmoid_binary_cross_entropy(fake_val, jnp.full_like(fake_val, 0.1)))


def lsgan_dis(real_val: Array, fake_val: Array) -> Array:
    """Computes the Least Squares GAN (LSGAN) loss for the discriminator.

    Args:
        real_val: Discriminator outputs on real samples of shape `(batch_size, 1)`.
        fake_val: Discriminator outputs on fake samples of shape `(batch_size, 1)`.

    Returns:
        Scalar sum of mean squared errors against targets `1.0` (real) and `0.0` (fake).
    """
    real = jnp.full((real_val.shape[0],), 1.0, dtype=jnp.float32)
    fake = jnp.full((fake_val.shape[0],), 0.0, dtype=jnp.float32)

    d_r = jnp.mean((real_val - real) ** 2)
    d_f = jnp.mean((fake_val - fake) ** 2)

    return d_r + d_f


def grad_pen(
    D: Discriminator, real: Array, fake: Array, phi: float, *, key: PRNGKeyArray
) -> Array:
    """Computes the WGAN-GP gradient penalty along random interpolations between real and fake data.

    Args:
        D: Discriminator model.
        real: Batch of real time series of shape `(batch_size, seq_len, channels)`.
        fake: Batch of generated time series of shape `(batch_size, seq_len, channels)`.
        phi: Target gradient norm scale factor (typically `1.0`).
        key: JAX PRNG key for interpolation coefficients and discriminator dropout.

    Returns:
        Scalar mean squared deviation of gradient L2 norms from `phi`.
    """
    k1, k2 = jax.random.split(key)
    alpha = jax.random.uniform(
        k1, shape=(real.shape[0],) + (1,) * (real.ndim - 1), dtype=real.dtype
    )

    interp = alpha * real + ((1 - alpha) * fake)

    def score(x, k):
        return D(x, key=k).squeeze()

    keys = jax.random.split(k2, interp.shape[0])
    grads = jax.vmap(eqx.filter_grad(score), in_axes=(0, 0))(interp, keys)

    norms = jnp.sqrt(jnp.sum(grads.reshape(real.shape[0], -1) ** 2, axis=1) + 1e-12)

    return jnp.mean((norms - phi) ** 2)


def wgangp_disc(
    real_val: Array,
    fake_val: Array,
    disc: Discriminator,
    x: Array,
    fake: Array,
    phi: float,
    *,
    key: PRNGKeyArray,
) -> Array:
    """Computes the Wasserstein GAN with Gradient Penalty (WGAN-GP) discriminator loss.

    Includes an additional drift regularization term `mean(real_val)^2 + 1e-3`.

    Args:
        real_val: Discriminator critic scores on real samples.
        fake_val: Discriminator critic scores on generated samples.
        disc: Discriminator model used to compute input gradients.
        x: Real input batch.
        fake: Generated fake batch.
        phi: Gradient norm target scale factor.
        key: JAX PRNG key forwarded to `grad_pen`.

    Returns:
        Scalar WGAN-GP discriminator loss.
    """
    penalty = grad_pen(disc, x, fake, phi, key=key)

    d_loss = -jnp.mean(real_val) + jnp.mean(fake_val) + penalty * 10 / (phi**2)
    return d_loss + jnp.mean(real_val) ** 2 + 1e-3


@eqx.filter_jit
def disc_step(
    disc: Discriminator,
    gen: Generator,
    x: Array,
    z: Array,
    *,
    key: PRNGKeyArray,
    **kwargs,
) -> Array | None:
    """Computes the discriminator loss for a single training batch.

    Generates detached fake samples from `z` and evaluates the selected adversarial loss
    (`"hinge"`, `"standard"`, `"lsgan"`, `"wgangp"`, or `"wgangp-mode"`).

    Args:
        disc: Discriminator model.
        gen: Generator model (frozen via `stop_gradient`).
        x: Batch of real time series of shape `(batch_size, seq_len, channels)`.
        z: Batch of latent noise vectors of shape `(batch_size, latent_dim)`.
        key: JAX PRNG key for forward passes and gradient penalty.
        **kwargs: Training hyperparameters containing `"loss"` and optionally `"phi"`.

    Returns:
        Scalar discriminator loss array, or `None` if `kwargs["loss"]` is unrecognized.
    """
    key, *keys = jax.random.split(key, x.shape[0] + 1)
    keys = jnp.stack(keys)
    real_validity = forward(disc, x, keys)
    key, *keys = jax.random.split(key, x.shape[0] + 1)
    keys = jnp.stack(keys)
    fake = jax.lax.stop_gradient(forward(gen, z, keys))
    key, *keys = jax.random.split(key, x.shape[0] + 1)
    keys = jnp.stack(keys)
    fake_validity = forward(disc, fake, keys)

    if kwargs["loss"] == "hinge":
        return hinge_loss(real_validity, fake_validity)
    if kwargs["loss"] == "standard":
        return standard_loss_disc(real_validity, fake_validity)
    if kwargs["loss"] == "lsgan":
        return lsgan_dis(real_validity, fake_validity)
    if kwargs["loss"] == "wgangp" or kwargs["loss"] == "wgangp-mode":
        _, sk = jax.random.split(key)
        return wgangp_disc(
            real_validity, fake_validity, disc, x, fake, kwargs["phi"], key=sk
        )


def standard_loss_gen(fake_val: Array) -> Array:
    """Computes non-saturating binary cross-entropy loss for the generator.

    Args:
        fake_val: Discriminator logits on generated samples.

    Returns:
        Scalar generator BCE loss against target `1.0`.
    """
    return jnp.mean(sigmoid_binary_cross_entropy(fake_val, jnp.ones_like(fake_val)))


def lsgan_gen(fake_val: Array) -> Array:
    """Computes the Least Squares GAN (LSGAN) loss for the generator.

    Args:
        fake_val: Discriminator outputs on generated samples of shape `(batch_size, 1)`.

    Returns:
        Scalar mean squared error against target `1.0`.
    """
    real = jnp.full((fake_val.shape[0], fake_val.shape[1]), 1.0, dtype=jnp.float32)
    return jnp.mean((fake_val - real) ** 2)


def wgangp_gen(gen_img: Array, fake_val: Array, z: Array, **kwargs) -> Array:
    """Computes WGAN-GP generator loss with mode-seeking diversity regularization.

    Encourages diverse outputs by maximizing the ratio of pairwise output distances
    to pairwise latent distances between split halves of the batch.

    Args:
        gen_img: Generated samples of shape `(gen_batch_size, seq_len, channels)`.
        fake_val: Discriminator critic scores on `gen_img`.
        z: Latent noise vectors of shape `(gen_batch_size, latent_dim)`.
        **kwargs: Hyperparameters containing `"gen_batch_size"`.

    Returns:
        Scalar WGAN-GP mode-seeking generator loss.
    """
    fake1 = gen_img[kwargs["gen_batch_size"] // 2 :]
    fake2 = gen_img[: kwargs["gen_batch_size"] // 2]
    z1 = z[kwargs["gen_batch_size"] // 2 :]
    z2 = z[: kwargs["gen_batch_size"] // 2]

    lz = jnp.mean(jnp.abs(fake2 - fake1)) / jnp.mean(jnp.abs(z2 - z1))
    return -jnp.mean(fake_val) + 1 / (lz + 1e-5)


@eqx.filter_jit
def gen_step(
    gen: Generator,
    disc: Discriminator,
    *,
    key: PRNGKeyArray,
    **kwargs,
) -> Array:
    """Computes the generator loss over `accumulated_times` gradient accumulation steps.

    Args:
        gen: Generator model.
        disc: Discriminator model.
        key: JAX PRNG key for latent sampling and forward passes.
        **kwargs: Hyperparameters including `"accumulated_times"`, `"gen_batch_size"`,
            `"latent_dim"`, and `"loss"`.

    Returns:
        Scalar accumulated generator loss.
    """
    loss = jnp.array([0], dtype=jnp.float32)
    for _ in range(kwargs["accumulated_times"]):
        key, subkey1, subkey2, subkey3 = jax.random.split(key, 4)
        z = jax.random.normal(
            subkey1, (kwargs["gen_batch_size"], kwargs["latent_dim"]), dtype=jnp.float32
        )

        g = forward(gen, z, jax.random.split(subkey2, z.shape[0]))
        fake_validity = forward(disc, g, jax.random.split(subkey3, g.shape[0]))

        if kwargs["loss"] == "standard":
            g_loss = standard_loss_gen(fake_validity) / kwargs["accumulated_times"]
        elif kwargs["loss"] == "lsgan":
            g_loss = lsgan_gen(fake_validity) / kwargs["accumulated_times"]
        elif kwargs["loss"] == "wgangp-mode":
            g_loss = (
                wgangp_gen(g, fake_validity, z, **kwargs) / kwargs["accumulated_times"]
            )
        else:
            g_loss = -jnp.mean(fake_validity) / kwargs["accumulated_times"]
        loss += g_loss
    return loss.sum()


@eqx.filter_jit
def train_step(
    gen: Generator,
    disc: Discriminator,
    X: Array,
    g_optim: GradientTransformationExtraArgs,
    d_optim: GradientTransformationExtraArgs,
    g_opt_state: PyTree,
    d_opt_state: PyTree,
    *,
    key: PRNGKeyArray,
    **kwargs,
) -> tuple[Array | None, Array, Generator, Discriminator, PyTree, PyTree]:
    """Executes one joint JIT-compiled optimization step for the discriminator and generator.

    Args:
        gen: Current `Generator` model.
        disc: Current `Discriminator` model.
        X: Batch of real time series of shape `(batch_size, seq_len, channels)`.
        g_optim: Optax optimizer transformation for the generator.
        d_optim: Optax optimizer transformation for the discriminator.
        g_opt_state: Current Optax optimizer state for the generator.
        d_opt_state: Current Optax optimizer state for the discriminator.
        key: JAX PRNG key for noise sampling and stochastic layers.
        **kwargs: Training hyperparameters forwarded to `disc_step` and `gen_step`.

    Returns:
        A 6-tuple `(d_loss, g_loss, gen, disc, g_opt_state, d_opt_state)` containing
        the scalar losses, updated models, and updated optimizer states.
    """
    k1, k2 = jax.random.split(key)
    z = jax.random.normal(k1, (X.shape[0], kwargs["latent_dim"]))

    d_loss, grads = eqx.filter_value_and_grad(disc_step)(
        disc, gen, X, z, key=k1, **kwargs
    )

    updates, d_opt_state = d_optim.update(
        grads, d_opt_state, eqx.filter(disc, eqx.is_inexact_array)
    )

    disc = eqx.apply_updates(disc, updates)

    g_loss, grads = eqx.filter_value_and_grad(gen_step)(gen, disc, key=k2, **kwargs)

    updates, g_opt_state = g_optim.update(
        grads, g_opt_state, eqx.filter(gen, eqx.is_inexact_array)
    )

    gen = eqx.apply_updates(gen, updates)

    return d_loss, g_loss, gen, disc, g_opt_state, d_opt_state


def train_TTSGAN(
    train_ds: Dataset,
    test_ds: Dataset,
    lr: float,
    *,
    seed: int,
    key: PRNGKeyArray,
    **kwargs,
) -> Generator:
    """Trains a TTS-GAN model with checkpointing, device replication, and validation evaluation.

    Initializes the `Generator` and `Discriminator`, configures Optax optimizers with
    gradient norm clipping and optional linear decay schedules, restores from any existing
    Orbax checkpoint, runs the training loop across epochs, and returns the trained
    `Generator` in inference mode.

    Args:
        train_ds: Training `Dataset` containing sequences of shape `(N, seq_len, feat_dim)`.
        test_ds: Validation/test `Dataset` evaluated at the end of each epoch using LSGAN loss.
        lr: Base learning rate for the generator.
        seed: Integer random seed for deterministic data shuffling.
        key: JAX PRNG key for model initialization, sampling, and training steps.
        **kwargs: Training configuration dictionary requiring keys:
            - `batch_size` (int): Training and evaluation mini-batch size.
            - `patch_size` (int): Temporal patch size for generator/discriminator.
            - `latent_dim` (int): Dimensionality of generator latent noise.
            - `dropout` (float): Dropout probability for attention and MLP blocks.
            - `lr_schedule` (str | None): If `None`, uses constant LR; otherwise linear decay to 0.
            - `d_lr` (float): Base learning rate for the discriminator.
            - `max_iter` (int): Total training iterations used to compute epoch count and LR schedule.
            - `optimizer` (str): Optimizer choice (`"adam"` or `"adamw"`).
            - `b1`, `b2` (float): Adam beta parameters (when `optimizer == "adam"`).
            - `weight_decay` (float): Weight decay coefficient (when `optimizer == "adamw"`).
            - `dir` (str): Directory path for saving/restoring checkpoints.
            - `every` (int): Checkpoint save frequency in epochs.
            - `keep` (int): Maximum number of checkpoints to retain.
            - `loss` (str): Adversarial loss objective (`"hinge"`, `"standard"`, `"lsgan"`, `"wgangp"`, `"wgangp-mode"`).
            - `accumulated_times` (int): Gradient accumulation steps per generator update.
            - `gen_batch_size` (int): Batch size per generator accumulation step.
            - `phi` (float, optional): Gradient penalty target norm for WGAN-GP losses.

    Returns:
        The trained `Generator` module set to inference mode (`inference=True`).
    """
    key, subkey1, subkey2 = jax.random.split(key, 3)
    seq_len = train_ds._data.shape[-2]
    feat_dim = train_ds._data.shape[-1]
    train = dataloader(train_ds, batch_size=kwargs["batch_size"], seed=seed)
    test = dataloader(test_ds, batch_size=kwargs["batch_size"], seed=seed)
    train_it = iter(train)

    gen = Generator(
        seq_len,
        patch_size=kwargs["patch_size"],
        channels=feat_dim,
        latent_dim=kwargs["latent_dim"],
        forward_drop=kwargs["dropout"],
        attn_drop=kwargs["dropout"],
        key=subkey1,
    )

    disc = Discriminator(
        seq_len,
        patch_size=kwargs["patch_size"],
        in_channels=feat_dim,
        forward_drop=kwargs["dropout"],
        attn_drop=kwargs["dropout"],
        key=subkey2,
    )

    if kwargs["lr_schedule"] == None:
        g_lr = lr
        d_lr = kwargs["d_lr"]
    else:
        g_lr = linear_schedule(lr, 0.0, kwargs["max_iter"])
        d_lr = linear_schedule(kwargs["d_lr"], 0.0, kwargs["max_iter"])

    if kwargs["optimizer"] == "adam":
        g_optim = adam(
            g_lr,
            b1=kwargs["b1"],
            b2=kwargs["b2"],
        )
        d_optim = adam(
            d_lr,
            b1=kwargs["b1"],
            b2=kwargs["b2"],
        )

    if kwargs["optimizer"] == "adamw":
        g_optim = adamw(
            g_lr,
            weight_decay=kwargs["weight_decay"],
        )
        d_optim = adamw(
            d_lr,
            weight_decay=kwargs["weight_decay"],
        )

    g_optim = chain(clip_by_global_norm(5.0), g_optim)
    d_optim = chain(clip_by_global_norm(5.0), d_optim)

    g_opt_state = g_optim.init(eqx.filter(gen, eqx.is_inexact_array))
    d_opt_state = d_optim.init(eqx.filter(disc, eqx.is_inexact_array))

    epochs = (
        jnp.ceil(
            kwargs["max_iter"]
            / jnp.ceil(train_ds._data.shape[0] / kwargs["batch_size"])
        )
        .astype(jnp.int32)
        .item()
    )

    mgr = make_manager(kwargs["dir"], kwargs["every"], kwargs["keep"])
    state = {
        "models": (gen, disc),
        "opt": (g_opt_state, d_opt_state),
        "key": key,
    }

    (state, start, train_it, meta) = restore(mgr, state, train_it)

    shard = Sharding()
    model = shard.replicate(state["models"])
    opt_state = shard.replicate(state["opt"])
    key = shard.replicate(state["key"])

    gen, disc = model
    g_opt_state, d_opt_state = opt_state

    if start < epochs:
        pbar = tqdm(range(start, epochs), total=epochs - start, desc="training")
        gen = eqx.nn.inference_mode(gen, False)
        disc = eqx.nn.inference_mode(disc, False)
        d_losses = []
        g_losses = []
        for step in pbar:
            (gen, disc) = eqx.nn.inference_mode((gen, disc), False)
            train_it = iter(train)
            while True:
                try:
                    x = next(train_it)
                    subkey, key = jax.random.split(key)
                    d_loss, g_loss, gen, disc, g_opt_state, d_opt_state = train_step(
                        gen,
                        disc,
                        x,
                        g_optim,
                        d_optim,
                        g_opt_state,
                        d_opt_state,
                        key=subkey,
                        **kwargs,
                    )
                    d_losses.append(d_loss)
                    g_losses.append(g_loss)

                except StopIteration:
                    break
            save(
                mgr,
                step + 1,
                (gen, disc),  # ty: ignore[invalid-argument-type]
                (g_opt_state, d_opt_state),
                key,
                train_it,
                **meta,
            )
            (gen, disc) = eqx.nn.inference_mode((gen, disc), True)

            g_test = []
            d_test = []
            for x_test in test:
                key, subkey = jax.random.split(key)
                z = jax.random.normal(
                    subkey, (x_test.shape[0], kwargs["latent_dim"]), dtype=jnp.float32
                )
                g = forward(gen, z, jax.random.split(key, z.shape[0]))
                fake_validity = forward(disc, g, jax.random.split(key, g.shape[0]))
                real_validity = forward(disc, x_test, jax.random.split(key, g.shape[0]))

                d_test.append(lsgan_dis(real_validity, fake_validity))
                g_test.append(lsgan_gen(fake_validity))

            pbar.set_postfix(
                {
                    "train discriminator loss": jnp.mean(jnp.array(d_losses)),
                    "train generator loss": jnp.mean(jnp.array(g_losses)),
                    "test discriminator loss": jnp.mean(jnp.array(d_test)),
                    "test generator loss": jnp.mean(jnp.array(g_test)),
                }
            )
            d_losses = []
            g_losses = []
    if not meta.get("done", False):
        meta["done"] = True
        save(
            mgr,
            epochs + 1,
            (gen, disc),  # ty: ignore[invalid-argument-type]
            (g_opt_state, d_opt_state),
            key,
            train_it,
            force=True,
            **meta,
        )
    mgr.wait_until_finished()
    gen = eqx.nn.inference_mode(gen, True)
    return gen

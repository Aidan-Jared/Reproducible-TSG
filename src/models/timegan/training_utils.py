"""Three-phase loss functions and JAX/Optax training pipeline for TimeGAN.

Based on the paper:
    Jinsung Yoon, Daniel Jarrett, and Mihaela van der Schaar,
    "Time-series Generative Adversarial Networks,"
    in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 32, 2019.
    Link: https://papers.nips.cc/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html

Loss weights, 3-stage training schedule (Embedding -> Supervisor -> Joint), and
discriminator threshold heuristics adapted from:
    https://github.com/jsyoon0823/TimeGAN
"""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray, PyTree
from optax import GradientTransformationExtraArgs, adam, sigmoid_binary_cross_entropy
from tqdm import tqdm

from src.models.utils import make_manager, restore, save
from src.utils import Dataset, Sharding, dataloader

from .TimeGAN import RNNBlock, TimeGAN


def discriminator_loss(
    Y_real: Array, Y_fake: Array, Y_fake_e: Array, gamma: int = 1
) -> Array:
    """Computes the TimeGAN discriminator binary cross-entropy loss across real, supervised, and unsupervised sequences.

    Args:
        Y_real: Discriminator logits on real latent embeddings `H`.
        Y_fake: Discriminator logits on supervised synthetic latent sequences `H_hat`.
        Y_fake_e: Discriminator logits on unsupervised synthetic latent sequences `E_hat`.
        gamma: Weighting factor for the unsupervised fake loss term (defaults to `1`).

    Returns:
        Scalar combined discriminator loss.
    """
    real = jnp.mean(sigmoid_binary_cross_entropy(Y_real, jnp.ones_like(Y_real)))
    fake = jnp.mean(sigmoid_binary_cross_entropy(Y_fake, jnp.zeros_like(Y_fake)))
    fake_e = jnp.mean(sigmoid_binary_cross_entropy(Y_fake_e, jnp.zeros_like(Y_fake_e)))
    return real + fake + (gamma * fake_e)


def moment_loss(x_hat: Array, x: Array) -> Array:
    """Computes first- and second-moment matching loss between synthetic and real sequences.

    Penalizes L1 differences in batch mean and standard deviation across time and features.

    Args:
        x_hat: Generated sequences of shape `(batch_size, seq_len, feat_dim)`.
        x: Real sequences of shape `(batch_size, seq_len, feat_dim)`.

    Returns:
        Scalar sum of standard-deviation L1 error and mean L1 error.
    """
    mean_hat = jnp.mean(x_hat, axis=0)
    var_hat = jnp.var(x_hat, axis=0)
    mean_x = jnp.mean(x, axis=0)
    var_x = jnp.var(x, axis=0)
    g_loss_v1 = jnp.mean(jnp.abs(jnp.sqrt(var_hat + 1e-6) - jnp.sqrt(var_x + 1e-6)))
    g_loss_v2 = jnp.mean(jnp.abs(mean_hat - mean_x))
    return g_loss_v1 + g_loss_v2


def gen_loss(
    X: Array,
    H: Array,
    H_hat_s: Array,
    X_hat: Array,
    Y_fake: Array,
    Y_fake_e: Array,
    gamma: int = 1,
) -> Array:
    """Computes the composite TimeGAN generator loss (adversarial + stepwise supervised + moment matching).

    Args:
        X: Real input batch of shape `(batch_size, seq_len, feat_dim)`.
        H: Embedded real latent sequences of shape `(batch_size, seq_len, hidden_size)`.
        H_hat_s: One-step-ahead supervisor predictions on `H` of shape `(batch_size, seq_len, hidden_size)`.
        X_hat: Reconstructed synthetic sequences of shape `(batch_size, seq_len, feat_dim)`.
        Y_fake: Discriminator logits on supervised synthetic latent sequences `H_hat`.
        Y_fake_e: Discriminator logits on unsupervised synthetic latent sequences `E_hat`.
        gamma: Weighting factor for the unsupervised adversarial term (defaults to `1`).

    Returns:
        Scalar total generator loss `G_u + gamma * G_u_e + 100 * sqrt(G_s) + 100 * G_v`.
    """
    # adv loss
    G_u = jnp.mean(
        sigmoid_binary_cross_entropy(
            Y_fake,
            jnp.ones_like(Y_fake),
        )
    )
    G_u_e = jnp.mean(
        sigmoid_binary_cross_entropy(
            Y_fake_e,
            jnp.ones_like(Y_fake_e),
        )
    )

    # super loss
    G_s = jnp.mean((H[:, 1:, :] - H_hat_s[:, :-1, :]) ** 2)

    # two moments
    G_v = moment_loss(X_hat, X)

    return G_u + (gamma * G_u_e) + 100 * jnp.sqrt(G_s) + 100 * G_v


def emb_loss1(
    X: Array,
    X_tilde: Array,
) -> Array:
    """Computes Stage-1 autoencoder reconstruction loss ($10 \\sqrt{\\text{MSE}}$).

    Args:
        X: Real input sequences of shape `(batch_size, seq_len, feat_dim)`.
        X_tilde: Autoencoder-reconstructed sequences of shape `(batch_size, seq_len, feat_dim)`.

    Returns:
        Scalar scaled root-mean-square reconstruction error.
    """
    return 10 * jnp.sqrt(jnp.mean((X - X_tilde) ** 2))


def emb_loss2(
    X: Array,
    X_tilde: Array,
    G_s: Array,
) -> Array:
    """Computes Stage-3 joint embedder/recovery loss combining reconstruction and supervised loss.

    Args:
        X: Real input sequences of shape `(batch_size, seq_len, feat_dim)`.
        X_tilde: Reconstructed sequences of shape `(batch_size, seq_len, feat_dim)`.
        G_s: Scalar stepwise supervised latent prediction MSE.

    Returns:
        Scalar joint embedding loss `emb_loss1(X, X_tilde) + 0.1 * G_s`.
    """
    return emb_loss1(X, X_tilde) + 0.1 * G_s


def emb_loss_fn(es, x) -> Array:
    """Forward pass and loss evaluation for Stage-1 Embedder + Recovery pretraining.

    Args:
        es: Tuple `(emb, rec)` of Embedder and Recovery `RNNBlock` modules.
        x: Batch of real time series of shape `(batch_size, seq_len, feat_dim)`.

    Returns:
        Scalar reconstruction loss from `emb_loss1`.
    """
    emb, rec = es
    H = jax.vmap(emb)(x)
    X_tilde = jax.vmap(rec)(H)
    return emb_loss1(x, X_tilde)


def sup_loss_fn(sup, emb, x) -> Array:
    """Forward pass and one-step-ahead latent MSE loss for Stage-2 Supervisor pretraining.

    Args:
        sup: Supervisor `RNNBlock` module.
        emb: Frozen Embedder `RNNBlock` module.
        x: Batch of real time series of shape `(batch_size, seq_len, feat_dim)`.

    Returns:
        Scalar mean squared prediction error between `H[:, 1:]` and `H_hat_s[:, :-1]`.
    """
    H = jax.vmap(emb)(x)
    H_hat_s = jax.vmap(sup)(H)
    return jnp.mean((H[:, 1:] - H_hat_s[:, :-1]) ** 2)


def g_loss_fn(gs, rest, x, z, gamma=1) -> Array:
    """Forward pass and loss evaluation for joint Generator + Supervisor updates.

    Args:
        gs: Tuple `(gen, sup)` of trainable Generator and Supervisor modules.
        rest: Tuple `(emb, rec, disc)` of frozen Embedder, Recovery, and Discriminator modules.
        x: Batch of real time series of shape `(batch_size, seq_len, feat_dim)`.
        z: Batch of uniform random noise of shape `(batch_size, seq_len, feat_dim)`.
        gamma: Unsupervised adversarial loss weight.

    Returns:
        Scalar total generator loss from `gen_loss`.
    """
    gen, sup = gs
    emb, rec, disc = rest
    H = jax.vmap(emb)(x)
    E_hat = jax.vmap(gen)(z)
    H_hat = jax.vmap(sup)(E_hat)
    H_hat_s = jax.vmap(sup)(H)
    X_hat = jax.vmap(rec)(H_hat)
    return gen_loss(
        x, H, H_hat_s, X_hat, jax.vmap(disc)(H_hat), jax.vmap(disc)(E_hat), gamma
    )


def e_loss_fn(er, sup, x) -> Array:
    """Forward pass and loss evaluation for joint Embedder + Recovery updates.

    Args:
        er: Tuple `(emb, rec)` of trainable Embedder and Recovery modules.
        sup: Frozen Supervisor `RNNBlock` module.
        x: Batch of real time series of shape `(batch_size, seq_len, feat_dim)`.

    Returns:
        Scalar joint embedding loss from `emb_loss2`.
    """
    emb, rec = er
    H = jax.vmap(emb)(x)
    X_tilde = jax.vmap(rec)(H)
    H_hat_s = jax.vmap(sup)(H)
    G_s = jnp.mean((H[:, 1:] - H_hat_s[:, :-1]) ** 2)
    return emb_loss2(x, X_tilde, G_s)


def d_loss_fn(disc, rest, x, z, gamma=1):
    """Forward pass and loss evaluation for Discriminator updates.

    Args:
        disc: Trainable Discriminator `RNNBlock` module.
        rest: Tuple `(emb, gen, sup)` of frozen Embedder, Generator, and Supervisor modules.
        x: Batch of real time series of shape `(batch_size, seq_len, feat_dim)`.
        z: Batch of uniform random noise of shape `(batch_size, seq_len, feat_dim)`.
        gamma: Unsupervised adversarial loss weight.

    Returns:
        Scalar discriminator loss from `discriminator_loss`.
    """
    emb, gen, sup = rest
    H = jax.vmap(emb)(x)
    E_hat = jax.vmap(gen)(z)
    H_hat = jax.vmap(sup)(E_hat)
    return discriminator_loss(
        jax.vmap(disc)(H), jax.vmap(disc)(H_hat), jax.vmap(disc)(E_hat), gamma
    )


def make_step(loss_fn, optim, shard) -> Callable:
    """Constructs a JIT-compiled single-objective update function for Stage 1 or Stage 2.

    Args:
        loss_fn: Loss function accepting `(trainable, *args)`.
        optim: Optax optimizer transformation.
        shard: `Sharding` helper used to replicate updated parameters across devices.

    Returns:
        JIT-compiled step function `(trainable, opt_state, *args) -> (trainable, opt_state, loss)`.
    """
    return eqx.filter_jit(
        lambda t, s, *a: apply_update(loss_fn, optim, shard, t, s, *a)
    )


def make_joint_step(opt: GradientTransformationExtraArgs, shard: Sharding):
    """Constructs the JIT-compiled Stage-3 joint adversarial and supervised training step.

    Performs two consecutive `(Generator + Supervisor)` and `(Embedder + Recovery)` update
    cycles followed by a conditional `Discriminator` update (skipped if discriminator loss
    is already `<= 0.15`, matching Yoon et al., 2019).

    Args:
        opt: Shared Optax optimizer transformation.
        shard: `Sharding` helper for multi-device parameter replication.

    Returns:
        JIT-compiled `joint(models, opt_states, d_l, xs, key)` step function.
    """

    @eqx.filter_jit
    def joint(
        models: PyTree, opt_states: PyTree, d_l: Callable, xs: Array, key: PRNGKeyArray
    ) -> tuple[PyTree, PyTree, PyTree]:
        emb, rec, sup, gen, disc = models
        sR0, sS, sG, sR, sD = opt_states

        for j in range(2):
            key, k = jax.random.split(key)
            z = jax.random.uniform(k, xs[j].shape)
            (gen, sup), sG, g_l = apply_update(
                g_loss_fn, opt, shard, (gen, sup), sG, (emb, rec, disc), xs[j], z
            )
            (emb, rec), sR, e_l = apply_update(
                e_loss_fn, opt, shard, (emb, rec), sR, sup, xs[j]
            )

        key, k = jax.random.split(key)
        x = xs[2]
        z = jax.random.uniform(k, x.shape)
        dm = (emb, gen, sup)

        def update(args):
            disc, sD = args
            return apply_update(d_loss_fn, opt, shard, disc, sD, dm, x, z)

        def skip(args):
            disc, sD = args
            return disc, sD, d_l

        disc, sD, d_l = jax.lax.cond(
            d_loss_fn(disc, dm, x, z) > 0.15, update, skip, (disc, sD)
        )
        return (emb, rec, sup, gen, disc), (sR0, sS, sG, sR, sD), (g_l, e_l, d_l)

    return joint


def init(optim: PyTree, tree: PyTree) -> PyTree:
    """Initializes an Optax optimizer state over the inexact array leaves of an Equinox PyTree.

    Args:
        optim: Optax optimizer transformation.
        tree: Equinox module or tuple of modules to optimize.

    Returns:
        Initialized Optax optimizer state PyTree.
    """
    return optim.init(eqx.filter(tree, eqx.is_inexact_array))


def apply_update(
    loss_fn: Callable,
    optim: PyTree,
    shard: Sharding,
    trainable: PyTree,
    opt_state: PyTree,
    *args,
) -> tuple[PyTree, PyTree, Array]:
    """Computes value and gradients for `loss_fn`, applies Optax updates, and replicates state.

    Args:
        loss_fn: Objective function taking `(trainable, *args)` and returning a scalar loss.
        optim: Optax optimizer transformation.
        shard: `Sharding` helper for device replication.
        trainable: Target Equinox module(s) being updated.
        opt_state: Current Optax optimizer state for `trainable`.
        *args: Additional positional arguments passed to `loss_fn`.

    Returns:
        A 3-tuple `(trainable, opt_state, loss)` with updated parameters, optimizer state,
        and scalar loss value.
    """
    loss, grads = eqx.filter_value_and_grad(loss_fn)(trainable, *args)
    updates, opt_state = optim.update(
        grads, opt_state, eqx.filter(trainable, eqx.is_inexact_array)
    )
    trainable = eqx.apply_updates(trainable, updates)
    trainable, opt_state = shard.replicate((trainable, opt_state))
    return trainable, opt_state, loss


def train_TimeGAN(
    train_ds: Dataset,
    test_ds: Dataset,
    lr: float,
    iterations: int,
    print_every: int = 100,
    *,
    seed: int,
    key: PRNGKeyArray,
    **kwargs,
) -> TimeGAN:
    """Trains a TimeGAN model (Yoon et al., 2019) across its three sequential training phases.

    Executes:
        1. **Embedding phase** (`iterations` steps): Pretrains `emb` and `rec` on reconstruction loss.
        2. **Supervisor phase** (`iterations` steps): Pretrains `sup` on one-step-ahead latent prediction.
        3. **Joint phase** (`iterations` steps): Jointly trains `gen`, `sup`, `emb`, `rec`, and `disc`
           with adversarial, supervised, and moment-matching objectives.

    Supports Orbax checkpoint saving/resumption across all three stages and multi-device
    data replication via `Sharding`.

    Args:
        train_ds: Training `Dataset` containing sequences of shape `(N, seq_len, feat_dim)`.
        test_ds: Validation/test `Dataset` (accepted for trainer signature uniformity).
        lr: Learning rate for the Adam optimizers across all sub-networks.
        iterations: Number of optimization iterations per training stage (`3 * iterations` total).
        print_every: Interval (in iterations) for saving checkpoints and updating progress bars.
        seed: Integer random seed for deterministic infinite dataloader shuffling.
        key: JAX PRNG key for initializing all five RNN sub-networks and sampling noise.
        **kwargs: Training configuration dictionary requiring keys:
            - `batch_size` (int): Mini-batch size for training steps.
            - `hidden_size` (int): Recurrent hidden dimension and latent embedding width.
            - `num_layers` (int): Number of stacked RNN layers (`sup` uses `max(1, num_layers - 1)`).
            - `cell_type` (str): Recurrent cell type (`"gru"` or `"lstm"`).
            - `dir` (str): Directory path for saving/restoring checkpoints.
            - `every` (int): Checkpoint save frequency configuration.
            - `keep` (int): Maximum number of checkpoints to retain.

    Returns:
        A `TimeGAN` inference module wrapping the trained `recovery`, `generator`, and
        `supervisor` networks.
    """
    keys = jax.random.split(key, 5)
    train = dataloader(
        train_ds, batch_size=kwargs["batch_size"], seed=seed, repeat=True
    )
    in_channels = train_ds._data.shape[-1]
    emb = RNNBlock(
        in_channels=in_channels,
        hidden_size=kwargs["hidden_size"],
        num_layers=kwargs["num_layers"],
        out_size=kwargs["hidden_size"],
        cell_type=kwargs["cell_type"],
        key=keys[0],
    )

    rec = RNNBlock(
        in_channels=kwargs["hidden_size"],
        hidden_size=kwargs["hidden_size"],
        num_layers=kwargs["num_layers"],
        out_size=in_channels,
        cell_type=kwargs["cell_type"],
        key=keys[1],
    )

    sup = RNNBlock(
        in_channels=kwargs["hidden_size"],
        hidden_size=kwargs["hidden_size"],
        num_layers=kwargs["num_layers"] - 1 if kwargs["num_layers"] > 1 else 1,
        out_size=kwargs["hidden_size"],
        cell_type=kwargs["cell_type"],
        key=keys[2],
    )

    gen = RNNBlock(
        in_channels=in_channels,
        hidden_size=kwargs["hidden_size"],
        num_layers=kwargs["num_layers"],
        out_size=kwargs["hidden_size"],
        cell_type=kwargs["cell_type"],
        key=keys[3],
    )
    disc = RNNBlock(
        in_channels=kwargs["hidden_size"],
        hidden_size=kwargs["hidden_size"],
        num_layers=kwargs["num_layers"],
        out_size=1,
        cell_type=kwargs["cell_type"],
        activation=False,
        key=keys[4],
    )

    # ---- 0. init setup ----

    it = iter(train)

    opt = adam(lr)
    gs, er, es = (gen, sup), (emb, rec), (emb, sup)

    mgr = make_manager(kwargs["dir"], kwargs["every"], kwargs["keep"])

    state = {
        "models": (emb, rec, sup, gen, disc),
        "opt": (
            init(opt, er),  # sR0
            init(opt, sup),  # sS
            init(opt, gs),  # sG
            init(opt, er),  # sR
            init(opt, disc),  # sD
        ),
        "key": key,
    }

    (state, start, it, meta) = restore(mgr, state, it)

    shard = Sharding()

    models = shard.replicate(state["models"])
    opt_state = shard.replicate(state["opt"])
    key = shard.replicate(state["key"])

    emb, rec, sup, gen, disc = models
    sR0, sS, sG, sR, sD = opt_state

    # ---- 1. embedder + recovery ----
    if not ("stage" in meta) or meta["stage"] == "embedder":
        es = (emb, rec)
        meta["stage"] = "embedder"
        pbar = tqdm(
            range(start, iterations), total=iterations - start, desc="embedding"
        )
        step_fn = make_step(emb_loss_fn, opt, shard)
        for i in pbar:
            es, sR0, loss = step_fn(es, sR0, next(it))
            if (i + 1) % print_every == 0:
                save(
                    mgr,
                    i + 1,
                    (es[0], es[1], sup, gen, disc),  # ty: ignore[invalid-argument-type]
                    (sR0, sS, sG, sR, sD),
                    key,
                    it,
                    **meta,
                )
                pbar.set_postfix(e_loss=float(loss))
        emb, rec = es
        meta["stage"] = "supervisor"
        start = iterations

    # ---- 2. supervisor only ----
    if meta["stage"] == "supervisor":
        step_fn = make_step(sup_loss_fn, opt, shard)
        pbar = tqdm(
            range(start, 2 * iterations),
            total=2 * iterations - start,
            desc="supervisor",
        )
        for i in pbar:
            sup, sS, loss = step_fn(sup, sS, emb, next(it))
            if (i + 1) % print_every == 0:
                save(
                    mgr,
                    i + 1,
                    (emb, rec, sup, gen, disc),  # ty: ignore[invalid-argument-type]
                    (sR0, sS, sG, sR, sD),
                    key,
                    it,
                    **meta,
                )
                pbar.set_postfix(s_loss=float(jnp.sqrt(loss)))
        meta["stage"] = "joint"
        start = 2 * iterations

    # ---- 3. joint ----
    if meta["stage"] == "joint" and start < 3 * iterations:
        joint = make_joint_step(opt, shard)
        d_l = jnp.array(jnp.nan, dtype=jnp.float32)
        pbar = tqdm(
            range(start, 3 * iterations), total=3 * iterations - start, desc="joint"
        )
        for i in pbar:
            key, k = jax.random.split(key)
            xs = tuple(next(it) for _ in range(3))
            (emb, rec, sup, gen, disc), (sR0, sS, sG, sR, sD), (g_l, e_l, d_l) = joint(
                (emb, rec, sup, gen, disc), (sR0, sS, sG, sR, sD), d_l, xs, k
            )

            if (i + 1) % print_every == 0:
                save(
                    mgr,
                    i + 1,
                    (emb, rec, sup, gen, disc),  # ty: ignore[invalid-argument-type]
                    (sR0, sS, sG, sR, sD),
                    key,
                    it,
                    **meta,
                )
                pbar.set_postfix(g=float(g_l), e=float(e_l), d=float(d_l))

    if not meta.get("done", False):
        meta["done"] = True
        save(
            mgr,
            3 * iterations + 1,  # own identifier for last checkpoint
            (emb, rec, sup, gen, disc),  # ty: ignore[invalid-argument-type]
            (sR0, sS, sG, sR, sD),
            key,
            it,
            force=True,
            **meta,
        )
    mgr.wait_until_finished()

    timegan = TimeGAN(rec, gen, sup, train_ds._data.shape[1])

    return timegan

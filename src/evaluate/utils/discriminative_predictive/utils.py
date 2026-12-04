"""Training loops and loss functions for TimeGAN post-hoc discriminative and predictive scores.

Trains `RNNEval` classifiers to distinguish real vs. synthetic sequences (discriminative score,
$|0.5 - \\text{acc}|$) and `RNNEval` predictors trained on synthetic data to forecast the
final feature channel on real data (predictive score, MAE), following:
    Jinsung Yoon, Daniel Jarrett, and Mihaela van der Schaar,
    "Time-series Generative Adversarial Networks,"
    in *Advances in Neural Information Processing Systems (NeurIPS)*, 2019.
"""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from grain import IterDataset
from jaxtyping import Array, PRNGKeyArray, PyTree
from optax import GradientTransformationExtraArgs, adam, sigmoid_binary_cross_entropy
from tqdm import tqdm

from src.utils import dataloader

from .rnn_evaluator import RNNEval


def data_prep(
    X: Array,
    X_syn: Array,
    split_p: float = 0.8,
    batch_size: int = 128,
    seed: int = 0,
    *,
    key: PRNGKeyArray,
) -> tuple[IterDataset, tuple[Array, Array]]:
    """Splits real and synthetic datasets into train/test partitions for discriminator training.

    Args:
        X: Real time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        split_p: Fraction of samples allocated to the training split (defaults to `0.8`).
        batch_size: Mini-batch size for the paired training dataloader.
        seed: Integer random seed for deterministic dataloader shuffling.
        key: JAX PRNG key for shuffling `X` and `X_syn` prior to splitting.

    Returns:
        A 2-tuple `(train_dataloader, (test_X, test_X_syn))` where `train_dataloader` yields
        paired batches of shape `(batch_size, 2, seq_len, feat_dim)`.
    """
    # data_t = extract_time(X)
    # data_t_syn = extract_time(X_syn)
    n = X.shape[0]

    subkey1, subkey2 = jax.random.split(key)

    def _split(X, *, key) -> tuple[Array, Array]:
        X = jax.random.permutation(key, X, axis=0)
        # t = jax.random.permutation(key, t, axis=0)
        train_X = X[: int(split_p * n)]
        # train_t = t[: int(split_p * n)]
        test_X = X[int(split_p * n) :]
        # test_t = t[int(split_p * n) :]
        return train_X, test_X

    train_X, test_X = _split(X, key=subkey1)
    train_X_syn, test_X_syn = _split(X_syn, key=subkey2)

    train = jnp.stack((train_X, train_X_syn), axis=1)

    train_dataloader = dataloader(
        train, num_epochs=None, batch_size=batch_size, seed=seed, repeat=True
    )
    return train_dataloader, (test_X, test_X_syn)


def discrim_loss(y: Array, y_syn: Array) -> Array:
    """Computes summed binary cross-entropy loss for real (`1`) and synthetic (`0`) logits.

    Args:
        y: Discriminator logits on real sequences of shape `(batch_size, 1)`.
        y_syn: Discriminator logits on synthetic sequences of shape `(batch_size, 1)`.

    Returns:
        Scalar combined binary cross-entropy loss.
    """
    loss_real = sigmoid_binary_cross_entropy(y, jnp.ones_like(y)).mean()
    loss_syn = sigmoid_binary_cross_entropy(y_syn, jnp.zeros_like(y_syn)).mean()
    return loss_real + loss_syn


def discrim_step(model: RNNEval, input: Array) -> Array:
    """Evaluates discriminator loss on a paired `(real, synthetic)` mini-batch.

    Args:
        model: `RNNEval` binary classifier.
        input: Paired batch of shape `(batch_size, 2, seq_len, feat_dim)`.

    Returns:
        Scalar discriminator loss.
    """
    # input = jnp.stack((X, X_syn), axis=0)
    output, _ = jax.vmap(jax.vmap(model, in_axes=(0)), in_axes=(0))(input)
    return discrim_loss(output[:, 0], output[:, 1])


def pred_loss(y: Array, pred: Array) -> Array:
    """Computes Mean Absolute Error (MAE) between ground-truth and predicted target sequences.

    Args:
        y: Ground-truth target sequence of shape `(batch_size, seq_len - 1, 1)`.
        pred: Predicted target sequence of shape `(batch_size, seq_len - 1, 1)`.

    Returns:
        Scalar mean absolute error.
    """
    return jnp.abs(y - pred).mean()


def pred_step(model: RNNEval, input: Array) -> Array:
    """Evaluates next-step prediction MAE on the last feature channel of `input`.

    Feeds `input[:, :-1, :-1]` into `model.sequence` and compares against `input[:, 1:, -1:]`.

    Args:
        model: `RNNEval` sequence-to-sequence predictor.
        input: Sequence batch of shape `(batch_size, seq_len, feat_dim)`.

    Returns:
        Scalar next-step prediction MAE.
    """
    out = jax.vmap(model.sequence)(input[..., :-1, :-1])  # (B, T-1, 1)
    return pred_loss(input[..., 1:, -1:], out)


@eqx.filter_jit
def train_step(
    model: RNNEval,
    X: Array,
    optim: GradientTransformationExtraArgs,
    opt_state: PyTree,
    model_step: Callable,
) -> tuple[RNNEval, PyTree, Array | float]:
    """Executes a single JIT-compiled gradient update step for `RNNEval`.

    Args:
        model: Current `RNNEval` model.
        X: Training mini-batch.
        optim: Optax optimizer transformation.
        opt_state: Current optimizer state.
        model_step: Loss callable (`discrim_step` or `pred_step`).

    Returns:
        A 3-tuple `(updated_model, updated_opt_state, loss)`.
    """
    loss, grads = eqx.filter_value_and_grad(model_step)(model, X)
    updates, opt_state = optim.update(grads, opt_state, eqx.filter(model, eqx.is_array))
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss


def train_discriminator(
    model: RNNEval,
    X: Array,
    X_syn: Array,
    iterations: int = 2000,
    batch_size: int = 128,
    seed: int = 0,
    *,
    key: PRNGKeyArray,
) -> Array:
    """Trains a post-hoc RNN discriminator and computes $|0.5 - \\text{accuracy}|$ on held-out data.

    Lower scores (closer to `0.0`) indicate that synthetic sequences are indistinguishable
    from real sequences.

    Args:
        model: Initialized `RNNEval` discriminator.
        X: Real time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        iterations: Number of Adam training iterations.
        batch_size: Mini-batch size per class.
        seed: Integer random seed for dataloader shuffling.
        key: JAX PRNG key for train/test splitting.

    Returns:
        Scalar discriminative score $|0.5 - \\text{acc}| \\in [0, 0.5]$.
    """
    optim = adam(
        learning_rate=0.001,
        b1=0.9,
        b2=0.999,
        eps=1e-8,
    )

    opt_state = optim.init(eqx.filter(model, eqx.is_array))

    train_loader, (test_X, test_X_syn) = data_prep(
        X, X_syn, batch_size=batch_size, seed=seed, key=key
    )

    pbar = tqdm(zip(range(iterations), train_loader), total=iterations)

    for step, batch in pbar:
        model, opt_state, loss = train_step(
            model, batch, optim, opt_state, discrim_step
        )
        if (step + 1) % 100 == 0:
            pbar.set_postfix({"loss": float(loss)})

    n_r, n_f = test_X.shape[0], test_X_syn.shape[0]
    p_r = jnp.concatenate(
        [jax.vmap(model)(test_X[i : i + 1024])[1] for i in range(0, len(test_X), 1024)]
    )  # (n_r, 1), sigmoid output
    p_f = jnp.concatenate(
        [
            jax.vmap(model)(test_X_syn[i : i + 1024])[1]
            for i in range(0, len(test_X_syn), 1024)
        ]
    )  # (n_f, 1)
    p = jnp.concatenate([p_r, p_f])[:, 0]  # (n_r + n_f,)
    label = jnp.concatenate([jnp.ones(n_r), jnp.zeros(n_f)])
    acc = jnp.mean((p > 0.5) == label)
    return jnp.abs(0.5 - acc)


def train_predictor(
    model: RNNEval,
    X: Array,
    X_syn: Array,
    iterations: int = 2000,
    batch_size: int = 128,
    seed: int = 0,
    *,
    key: PRNGKeyArray,
) -> Array:
    """Trains a post-hoc RNN predictor on synthetic data and evaluates next-step MAE on real data.

    Follows the Train-on-Synthetic, Test-on-Real (TSTR) protocol from TimeGAN (Yoon et al., 2019),
    predicting the final feature channel at $t+1$ from the preceding `feat_dim - 1` channels at $t$.

    Args:
        model: Initialized `RNNEval` sequence predictor.
        X: Real time-series test dataset of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic time-series training dataset of shape `(num_samples, seq_len, feat_dim)`.
        iterations: Number of Adam training iterations on `X_syn`.
        batch_size: Mini-batch size for synthetic training.
        seed: Integer random seed for dataloader shuffling.
        key: JAX PRNG key for shuffling real test samples prior to evaluation.

    Returns:
        Scalar predictive score (Mean Absolute Error on real sequences).
    """
    optim = adam(
        learning_rate=0.001,
        b1=0.9,
        b2=0.999,
        eps=1e-8,
    )

    opt_state = optim.init(eqx.filter(model, eqx.is_array))

    train_loader = dataloader(
        X_syn, num_epochs=None, batch_size=batch_size, seed=seed, repeat=True
    )

    pbar = tqdm(zip(range(iterations), train_loader), total=iterations)

    for step, batch in pbar:
        model, opt_state, loss = train_step(model, batch, optim, opt_state, pred_step)
        if (step + 1) % 100:
            pbar.set_postfix({"loss": float(loss)})

    idx = jax.random.permutation(key, X.shape[0])
    X = X[idx]
    dim = X_syn.shape[-1]
    test_X = X[:, :-1, : dim - 1]
    test_y = X[:, 1:, dim - 1 :]
    pred = jnp.concatenate(
        [
            jax.vmap(model.sequence)(test_X[i : i + 1024])
            for i in range(0, len(test_X), 1024)
        ]
    )
    return pred_loss(test_y, pred)

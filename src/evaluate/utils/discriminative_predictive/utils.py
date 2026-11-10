from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from grain import IterDataset
from jaxtyping import Array, PRNGKeyArray, PyTree
from optax import GradientTransformationExtraArgs, adam, sigmoid_binary_cross_entropy
from tqdm import tqdm

from src.utils import dataloader

from .rnn_evaluator import RNNEval

# def extract_time(data: Array):
#     time = jax.vmap(lambda x: len(x[:, 0]), in_axes=(0))(data)
#     return time, jnp.max(time, axis=0)


def data_prep(
    X: Array,
    X_syn: Array,
    split_p: float = 0.8,
    batch_size: int = 128,
    seed: int = 0,
    *,
    key: PRNGKeyArray,
) -> tuple[IterDataset, tuple[Array, Array]]:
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


def discrim_loss(y: Array, y_syn: Array):
    loss_real = sigmoid_binary_cross_entropy(y, jnp.ones_like(y)).mean()
    loss_syn = sigmoid_binary_cross_entropy(y_syn, jnp.zeros_like(y_syn)).mean()
    return loss_real + loss_syn


def discrim_step(model: RNNEval, input: Array):
    # input = jnp.stack((X, X_syn), axis=0)
    output, _ = jax.vmap(jax.vmap(model, in_axes=(0)), in_axes=(0))(input)
    return discrim_loss(output[0], output[1])


def pred_loss(y: Array, pred: Array):
    return jnp.abs(y - pred).mean()


def pred_step(model, input):
    out = jax.vmap(model.sequence)(input[..., :-1, :-1])  # (B, T-1, 1)
    return pred_loss(input[..., 1:, -1:], out)


@eqx.filter_jit
def train_step(
    model: RNNEval,
    X: Array,
    # X_syn: Array,
    optim: GradientTransformationExtraArgs,
    opt_state: PyTree,
    model_step: Callable,
) -> tuple[RNNEval, PyTree, Array | float]:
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
):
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
    _, p_r = jnp.concatenate(
        [jax.vmap(model)(test_X[i : i + 1024])[1] for i in range(0, len(test_X), 1024)]
    )  # (n_r, 1), sigmoid output
    _, p_f = jnp.concatenate(
        [
            jax.vmap(model)(test_X[i : i + 1024])[1]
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
):
    optim = adam(
        learning_rate=0.001,
        b1=0.9,
        b2=0.999,
        eps=1e-8,
    )

    opt_state = optim.init(eqx.filter(model, eqx.is_array))

    # dim = X_syn.shape[-1]
    # train_X = X_syn[:, :-1, : dim - 1]
    # train_y = X_syn[:, 1:, dim - 1 :]

    # train = jnp.concatenate((train_X, train_y), axis=-1)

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
        [jax.vmap(model)(test_X[i : i + 1024])[1] for i in range(0, len(test_X), 1024)]
    )
    return jnp.mean(jax.vmap(pred_loss, in_axes=(0, 0))(test_y, pred))

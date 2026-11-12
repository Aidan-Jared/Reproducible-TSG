import math

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox import nn
from jaxtyping import Array, PRNGKeyArray


def sampling(z_mean: Array, z_log_var: Array, *, key: PRNGKeyArray):
    eps = jax.random.normal(key, shape=(z_mean.shape[0],))
    return z_mean + jnp.exp(0.5 * z_log_var) * eps


class EncoderDense(eqx.Module):
    block: list[nn.Linear]
    fc1: nn.Linear
    fc2: nn.Linear
    inference: bool

    def __init__(
        self,
        in_channels: int,
        hidden_sizes: list | None,
        latent_dim: int,
        feat_dim: int,
        *,
        key: PRNGKeyArray,
    ):
        self.inference = False
        if hidden_sizes is None:
            hidden_sizes = [50, 100, 200]
        keys = jax.random.split(key, len(hidden_sizes) + 2)
        chans = [in_channels * feat_dim] + hidden_sizes
        self.block = [
            nn.Linear(chans[i], chans[i + 1], key=keys[i])
            for i in range(len(hidden_sizes))
        ]

        self.fc1 = nn.Linear(hidden_sizes[-1], latent_dim, key=keys[-2])
        self.fc2 = nn.Linear(hidden_sizes[-1], latent_dim, key=keys[-1])

    def __call__(self, x: Array, *, key: PRNGKeyArray, inference: None | bool = None):
        x = jnp.ravel(x)

        for layer in self.block:
            x = jax.nn.relu(layer(x))
        z_mean = self.fc1(x)

        if inference is None:
            inference = self.inference
        if inference:
            return z_mean
        z_log_var = self.fc2(x)

        return z_mean, z_log_var, sampling(z_mean, z_log_var, key=key)


class DecoderDense(eqx.Module):
    blocks: list[nn.Linear]
    fc1: nn.Linear
    t: int = eqx.field(static=True)
    c: int = eqx.field(static=True)
    inference: bool

    def __init__(
        self,
        in_channels: int,
        hidden_sizes: list | None,
        latent_dim: int,
        feat_dim: int,
        *,
        key: PRNGKeyArray,
    ):
        self.inference = False
        if hidden_sizes is None:
            hidden_sizes = [50, 100, 200]

        keys = jax.random.split(key, len(hidden_sizes) + 1)

        con = [latent_dim, *reversed(hidden_sizes)]

        self.blocks = [
            nn.Linear(
                con[i],
                con[i + 1],
                key=keys[i],
            )
            for i in range(len(hidden_sizes))
        ]

        self.fc1 = nn.Linear(con[-1], in_channels * feat_dim, key=keys[-1])
        self.t = in_channels
        self.c = feat_dim

    def __call__(self, x: Array, *, key: PRNGKeyArray):
        for layer in self.blocks:
            x = jax.nn.relu(layer(x))

        return self.fc1(x).reshape(self.t, self.c)


class EncoderCNN(eqx.Module):
    block: list[nn.Conv1d]
    fc1: nn.Linear
    fc2: nn.Linear
    inference: bool

    def __init__(
        self,
        seq_len: int,
        feat_dim: int,
        hidden_sizes: list | None,
        latent_dim: int,
        *,
        key: PRNGKeyArray,
    ):
        self.inference = False
        if hidden_sizes is None:
            hidden_sizes = [50, 100, 200]
        keys = jax.random.split(key, len(hidden_sizes) + 2)
        chans = [feat_dim] + hidden_sizes
        self.block = [
            nn.Conv1d(
                chans[i],
                chans[i + 1],
                kernel_size=3,
                stride=2,
                padding="SAME",
                key=keys[i],
            )
            for i in range(len(hidden_sizes))
        ]

        t = seq_len
        for _ in hidden_sizes:
            t = math.ceil(t / 2)
        flat_dim = hidden_sizes[-1] * t

        self.fc1 = nn.Linear(flat_dim, latent_dim, key=keys[-2])
        self.fc2 = nn.Linear(flat_dim, latent_dim, key=keys[-1])

    def __call__(self, x: Array, *, key: PRNGKeyArray, inference: None | bool = None):
        x = x.T
        for layer in self.block:
            x = jax.nn.relu(layer(x))
        x = jnp.ravel(x)
        z_mean = self.fc1(x)

        if inference is None:
            inference = self.inference  # ty: ignore[invalid-assignment]
        if inference:
            return z_mean
        z_log_var = self.fc2(x)

        return z_mean, z_log_var, sampling(z_mean, z_log_var, key=key)


class DecoderCNN(eqx.Module):
    fc1: nn.Linear
    blocks: list[nn.ConvTranspose1d]
    fc2: nn.Linear
    t: int = eqx.field(static=True)
    c: int = eqx.field(static=True)
    feat_dim: int = eqx.field(static=True)
    inference: bool

    def __init__(
        self,
        in_channels: int,
        hidden_sizes: list | None,
        latent_dim: int,
        feat_dim: int,
        *,
        key: PRNGKeyArray,
    ):
        self.inference = False
        self.feat_dim = feat_dim
        if hidden_sizes is None:
            hidden_sizes = [50, 100, 200]

        t = in_channels
        for _ in hidden_sizes:
            t = math.ceil(t / 2)
        self.t = t
        self.c = hidden_sizes[-1]

        flat_dim = hidden_sizes[-1] * t

        keys = jax.random.split(key, len(hidden_sizes) + 2)

        self.fc1 = nn.Linear(latent_dim, flat_dim, key=keys[0])

        con = [*reversed(hidden_sizes), feat_dim]

        self.blocks = [
            nn.ConvTranspose1d(
                in_channels=con[i],
                out_channels=con[i + 1],
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
                key=keys[i + 1],
            )
            for i in range(len(hidden_sizes))
        ]

        self.fc2 = nn.Linear(
            feat_dim * t * 2 ** len(hidden_sizes), in_channels * feat_dim, key=keys[-1]
        )

    def __call__(self, x: Array, *, key: PRNGKeyArray):
        x = jax.nn.relu(self.fc1(x)).reshape(self.c, self.t)

        for layer in self.blocks:
            x = jax.nn.relu(layer(x))

        x = jnp.ravel(x)

        return self.fc2(x).reshape(-1, self.feat_dim)


class TimeVAE(eqx.Module):
    encoder: EncoderCNN | EncoderDense
    decoder: DecoderCNN | DecoderDense
    inference: bool

    latent_dim: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        latent_dim: int,
        feat_dim: int,
        hidden_sizes: list | None = None,
        mode: str = "Conv",
        *,
        key: PRNGKeyArray,
    ):
        self.inference = False
        self.latent_dim = latent_dim
        subkey1, subkey2 = jax.random.split(key)
        if mode == "Conv":
            self.encoder = EncoderCNN(
                in_channels, feat_dim, hidden_sizes, latent_dim, key=subkey1
            )
            self.decoder = DecoderCNN(
                in_channels, hidden_sizes, latent_dim, feat_dim, key=subkey2
            )
        else:
            self.encoder = EncoderDense(
                in_channels, hidden_sizes, latent_dim, feat_dim, key=subkey1
            )
            self.decoder = DecoderDense(
                in_channels, hidden_sizes, latent_dim, feat_dim, key=subkey2
            )

    def noise(self, key: PRNGKeyArray, n: int):
        return jax.random.normal(key, (n, self.latent_dim))

    def __call__(self, x: Array, *, key: PRNGKeyArray, inference: None | bool = None):
        if inference is None:
            inference = self.inference
        if inference:
            # z = self.encoder(x, key=key)
            return self.decoder(x, key=key)
        else:
            z_mean, z_log_var, z = self.encoder(x, key=key)
            out = self.decoder(z, key=key)
            return out, z_mean, z_log_var

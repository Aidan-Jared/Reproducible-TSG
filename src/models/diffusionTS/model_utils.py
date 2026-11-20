import math

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox import nn
from jaxtyping import Array, PRNGKeyArray
from statsmodels.sandbox.tsa.fftarma import w


class moving_avg(eqx.Module):
    avg: nn.AvgPool1d
    kernel_size: int = eqx.field(static=True)

    def __init__(self, kernel_size: int, stride: int):
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def __call__(self, x: Array):
        front = jnp.tile(
            x[0:1, :],
            (1, self.kernel_size - 1 - math.floor((self.kernel_size - 1) // 2), 1),
        )
        end = jnp.tile(x[-1:, :], (1, math.floor((self.kernel_size - 1) // 2), 1))
        x = jnp.concat([front, x, end], axis=1)
        x = self.avg(jnp.permute_dims(x, (1, 0)))
        return jnp.permute_dims(x, (1, 0))


class series_decomp(eqx.Module):
    moving_avg: moving_avg

    def __init__(self, kernel_size: int):
        self.moving_avg = moving_avg(kernel_size, 1)

    def __call__(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class SinusodialPosEmb(eqx.Module):
    dim: int = eqx.field(static=True)

    def __init__(self, dim: int):
        self.dim = dim

    def __call__(self, x: Array) -> Array:
        half_dim = self.dim // 2

        emb = jnp.log(10_000) / (half_dim - 1)

        emb = jnp.exp(jnp.arange(0, half_dim, dtype=jnp.float32) * -emb)

        emb = x * emb  # x[:, None] * emb[None, :]
        emb = jnp.concat((jnp.sin(emb), jnp.cos(emb)), axis=-1)
        return emb


class AdaLayerNorm(eqx.Module):
    fc: nn.Linear
    emb: SinusodialPosEmb
    ln: nn.LayerNorm

    def __init__(
        self,
        n_emb: int,
        *,
        key: PRNGKeyArray,
    ):
        self.emb = SinusodialPosEmb(n_emb)
        self.fc = nn.Linear(n_emb, n_emb * 2, key=key)
        self.ln = nn.LayerNorm(n_emb, use_weight=False, use_bias=False)

    def __call__(
        self, x: Array, timestep: Array, label_emb: Array | None = None
    ) -> Array:
        emb = self.emb(timestep)

        if label_emb is not None:
            emb = emb + label_emb

        emb = jax.nn.silu(emb)

        emb = self.fc(emb)

        scale, shift = jnp.array_split(emb, 2, axis=0)

        x = jax.vmap(self.ln)(x) * (1 + scale) + shift

        return x


class LearnablePosEncoding(eqx.Module):
    drop: nn.Dropout
    pe: Array

    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
        max_len: int = 1024,
        *,
        key: PRNGKeyArray,
    ):
        self.drop = nn.Dropout(dropout)

        self.pe = jax.random.uniform(
            key, (max_len, d_model), dtype=jnp.float32, minval=-0.02, maxval=0.02
        )

    def __call__(self, x: Array, *, key: PRNGKeyArray):
        x = x + self.pe
        return self.drop(x, key=key)


class Conv_MLP(eqx.Module):
    drop: nn.Dropout
    conv: nn.Conv1d

    def __init__(
        self, in_dim: int, out_dim: int, resid_p: float = 0.0, *, key: PRNGKeyArray
    ):
        self.conv = nn.Conv1d(in_dim, out_dim, 3, stride=1, padding=1, key=key)

        self.drop = nn.Dropout(resid_p)

    def __call__(self, x: Array, *, key: PRNGKeyArray):
        # x = jnp.transpose(x, (0, 1))

        x = self.conv(x.T)

        x = self.drop(x, key=key)

        return x.T  # jnp.transpose(x, (0, 1))

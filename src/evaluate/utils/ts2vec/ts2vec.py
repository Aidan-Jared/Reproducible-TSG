from operator import ne

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray, PyTree
from numpy import asmatrix
from optax import GradientTransformationExtraArgs, adamw
from tqdm import tqdm


class SamePadConv(eqx.Module):
    conv: eqx.nn.Conv1d
    remove: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
        *,
        key: PRNGKeyArray,
    ):
        receptive_field = (kernel_size - 1) * dilation + 1
        padding = receptive_field // 2
        self.conv = eqx.nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
            groups=groups,
            key=key,
        )

        self.remove = 1 if receptive_field % 2 == 0 else 0

    def __call__(self, x: Array):
        out = self.conv(x)
        if self.remove > 0:
            out = out[:, :, : -self.remove]
        return out


class ConvBlock(eqx.Module):
    conv1: SamePadConv
    conv2: SamePadConv
    projector: eqx.nn.Conv1d | None

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        final: bool = False,
        *,
        key: PRNGKeyArray,
    ):
        subkey1, subkey2, subkey3 = jax.random.split(key, 3)
        self.conv1 = SamePadConv(
            in_channels, out_channels, kernel_size, dilation, key=subkey1
        )
        self.conv2 = SamePadConv(
            out_channels, out_channels, kernel_size, dilation, key=subkey2
        )
        self.projector = (
            eqx.nn.Conv1d(in_channels, out_channels, 1, key=subkey3)
            if in_channels != out_channels or final
            else None
        )

    def __call__(self, x):
        res = x if self.projector is None else self.projector(x)

        x = jax.nn.gelu(x)
        x = self.conv1(x)

        x = jax.nn.gelu(x)
        x = self.conv2(x)

        return x + res


class DilatedConvEncoder(eqx.Module):
    net: list[ConvBlock]

    def __init__(
        self, in_channels: int, channels: list, kernel_size: int, *, key: PRNGKeyArray
    ):
        keys = jax.random.split(key, len(channels))
        self.net = [
            ConvBlock(
                channels[idx - 1] if idx > 0 else in_channels,
                channels[idx],
                kernel_size,
                dilation=2**idx,
                final=(idx == len(channels) - 1),
                key=i,
            )
            for idx, i in enumerate(keys)
        ]

    def __call__(self, x):
        for layer in self.net:
            x = layer(x)
        return x


class TS2Encoder(eqx.Module):
    input_fc: eqx.nn.Linear
    feature_extractor: DilatedConvEncoder
    dropout: eqx.nn.Dropout
    mask_mode: str = eqx.field(static=True)
    inference: bool = False

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        hidden_dims: int = 64,
        depth: int = 10,
        mask_mode: str = "binomial",
        *,
        key: PRNGKeyArray,
    ):
        subkey1, subkey2 = jax.random.split(key)
        self.input_fc = eqx.nn.Linear(input_dims, hidden_dims, key=subkey1)
        self.feature_extractor = DilatedConvEncoder(
            hidden_dims,
            [hidden_dims] * depth + [output_dims],
            kernel_size=3,
            key=subkey2,
        )

        self.dropout = eqx.nn.Dropout(0.1)
        self.mask_mode = mask_mode
        self.inference = False

    def __call__(self, x, mask=None, *, key: PRNGKeyArray):
        nan_mask = jnp.any(jnp.isnan(x), -1, keepdims=True)
        x = jnp.where(nan_mask, 0.0 , x)
        # x = x.at[nan_mask].set(0)

        x = jax.vmap(self.input_fc)(x)

        subkey1, subkey2 = jax.random.split(key)

        if mask is None:
            if self.inference == False:
                mask = self.mask_mode
            else:
                mask = "all_true"

        if mask == "binomial":
            mask = jax.random.bernoulli(subkey1, p=0.5, shape=(x.shape[0], x.shape[1]))
        elif mask == "all_true":
            mask = jnp.zeros_like(x, dtype=jnp.bool_)

        x = jnp.where((mask & nan_mask) == False, x, 0)

        # x = x.transpose(1, 2)
        x = self.feature_extractor(x.T)
        x = self.dropout(x, key=subkey2)

        # x = x.transpose(1, 2)
        return x.T

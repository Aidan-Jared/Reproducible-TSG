"""Helper layers and decomposition modules for Diffusion-TS in JAX and Equinox.

Based on the paper:
    Xinyu Yuan and Yan Qiao,
    "Diffusion-TS: Interpretable Diffusion for General Time Series Generation,"
    in *International Conference on Learning Representations (ICLR)*, 2024.
    arXiv: https://arxiv.org/abs/2403.01742

Adapted from the official PyTorch implementation:
    https://github.com/Y-debug-sys/Diffusion-TS
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox import nn
from jaxtyping import Array, PRNGKeyArray


class moving_avg(eqx.Module):
    """Causal-padded 1D moving average filter for extracting smooth temporal trends.

    Pads both boundaries with edge values (`x[0:1]` and `x[-1:]`) so that 1D average
    pooling preserves the original sequence length.

    Attributes:
        avg: 1D average pooling layer with `stride=1` and `padding=0`.
        kernel_size: Window length of the moving average filter.
    """

    avg: nn.AvgPool1d
    kernel_size: int = eqx.field(static=True)

    def __init__(self, kernel_size: int, stride: int) -> None:
        """Initializes the moving_avg module.

        Args:
            kernel_size: Number of time steps in the averaging window.
            stride: Pooling stride (typically `1`).
        """
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def __call__(self, x: Array) -> Array:
        """Computes the moving average along the temporal axis.

        Args:
            x: Input sequence array of shape `(seq_len, feat_dim)`.

        Returns:
            Smoothed trend array of shape `(seq_len, feat_dim)`.
        """
        front = jnp.tile(
            x[0:1, :],
            (1, self.kernel_size - 1 - math.floor((self.kernel_size - 1) // 2), 1),
        )
        end = jnp.tile(x[-1:, :], (1, math.floor((self.kernel_size - 1) // 2), 1))
        x = jnp.concat([front, x, end], axis=1)
        x = self.avg(jnp.permute_dims(x, (1, 0)))
        return jnp.permute_dims(x, (1, 0))


class series_decomp(eqx.Module):
    """Time series seasonal-trend decomposition block using a moving average filter.

    Attributes:
        moving_avg: `moving_avg` module used to extract the trend component.
    """

    moving_avg: moving_avg

    def __init__(self, kernel_size: int) -> None:
        """Initializes the series_decomp module.

        Args:
            kernel_size: Moving average window size.
        """
        self.moving_avg = moving_avg(kernel_size, 1)

    def __call__(self, x: Array) -> tuple[Array, Array]:
        """Decomposes an input sequence into seasonal residual and moving-average trend.

        Args:
            x: Input sequence array of shape `(seq_len, feat_dim)`.

        Returns:
            A 2-tuple `(res, moving_mean)` where `res = x - moving_mean` is the seasonal
            residual and `moving_mean` is the trend, both of shape `(seq_len, feat_dim)`.
        """
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class SinusodialPosEmb(eqx.Module):
    """Sinusoidal diffusion timestep embedding module.

    Attributes:
        dim: Output embedding dimensionality (must be even).
    """

    dim: int = eqx.field(static=True)

    def __init__(self, dim: int) -> None:
        """Initializes the SinusodialPosEmb module.

        Args:
            dim: Dimensionality of the sinusoidal embedding vector.
        """
        self.dim = dim

    def __call__(self, x: Array) -> Array:
        """Encodes a scalar or 1-element diffusion timestep into sinusoidal features.

        Args:
            x: Diffusion timestep scalar/array.

        Returns:
            Sinusoidal embedding array of shape `(dim,)`.
        """
        half_dim = self.dim // 2

        emb = jnp.log(10_000) / (half_dim - 1)

        emb = jnp.exp(jnp.arange(0, half_dim, dtype=jnp.float32) * -emb)

        emb = x * emb  # x[:, None] * emb[None, :]
        emb = jnp.concat((jnp.sin(emb), jnp.cos(emb)), axis=-1)
        return emb


class AdaLayerNorm(eqx.Module):
    """Adaptive Layer Normalization (AdaLN) conditioned on diffusion timestep and optional labels.

    Modulates normalized sequence activations via learned scale and shift parameters
    derived from a sinusoidal timestep embedding.

    Attributes:
        fc: Linear projection mapping SiLU-activated timestep embeddings to `(scale, shift)`.
        emb: `SinusodialPosEmb` module encoding the diffusion step `t`.
        ln: Affine-free `nn.LayerNorm`.
    """

    fc: nn.Linear
    emb: SinusodialPosEmb
    ln: nn.LayerNorm

    def __init__(
        self,
        n_emb: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Initializes the AdaLayerNorm module.

        Args:
            n_emb: Feature/embedding dimension of normalized tokens.
            key: JAX PRNG key for initializing the modulation linear layer.
        """
        self.emb = SinusodialPosEmb(n_emb)
        self.fc = nn.Linear(n_emb, n_emb * 2, key=key)
        self.ln = nn.LayerNorm(n_emb, use_weight=False, use_bias=False)

    def __call__(
        self, x: Array, timestep: Array, label_emb: Array | None = None
    ) -> Array:
        """Applies timestep-modulated layer normalization across sequence tokens.

        Args:
            x: Input sequence array of shape `(seq_len, n_emb)`.
            timestep: Current diffusion timestep `t`.
            label_emb: Optional conditioning embedding added to the timestep embedding.

        Returns:
            Modulated sequence array of shape `(seq_len, n_emb)`.
        """
        emb = self.emb(timestep)

        if label_emb is not None:
            emb = emb + label_emb

        emb = jax.nn.silu(emb)

        emb = self.fc(emb)

        scale, shift = jnp.array_split(emb, 2, axis=0)

        x = jax.vmap(self.ln)(x) * (1 + scale) + shift

        return x


class LearnablePosEncoding(eqx.Module):
    """Additive learnable positional encoding with dropout.

    Attributes:
        drop: Dropout layer applied after adding positional embeddings.
        pe: Learnable positional embedding matrix of shape `(max_len, d_model)`.
    """

    drop: nn.Dropout
    pe: Array

    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
        max_len: int = 1024,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Initializes the LearnablePosEncoding module.

        Args:
            d_model: Token embedding dimension.
            dropout: Dropout probability applied to position-encoded tokens.
            max_len: Temporal sequence length of the positional embedding table.
            key: JAX PRNG key for uniform initialization in `[-0.02, 0.02]`.
        """
        self.drop = nn.Dropout(dropout)

        self.pe = jax.random.uniform(
            key, (max_len, d_model), dtype=jnp.float32, minval=-0.02, maxval=0.02
        )

    def __call__(self, x: Array, *, key: PRNGKeyArray) -> Array:
        """Adds positional embeddings to `x` and applies dropout.

        Args:
            x: Input sequence array of shape `(max_len, d_model)`.
            key: JAX PRNG key for dropout.

        Returns:
            Position-encoded sequence array of shape `(max_len, d_model)`.
        """
        x = x + self.pe
        return self.drop(x, key=key)


class Conv_MLP(eqx.Module):
    """1D convolutional input/output projection block with dropout.

    Used in Diffusion-TS to embed raw multivariate time series into model space (`emb`)
    and project decoder residuals back to feature space (`inverse`).

    Attributes:
        drop: Dropout layer applied to projected features.
        conv: 1D convolution (`kernel_size=3`, `padding=1`) operating along the time axis.
    """

    drop: nn.Dropout
    conv: nn.Conv1d

    def __init__(
        self, in_dim: int, out_dim: int, resid_p: float = 0.0, *, key: PRNGKeyArray
    ) -> None:
        """Initializes the Conv_MLP module.

        Args:
            in_dim: Number of input channels/features.
            out_dim: Number of output channels/features.
            resid_p: Dropout probability applied after convolution.
            key: JAX PRNG key for initializing the 1D convolution.
        """
        self.conv = nn.Conv1d(in_dim, out_dim, 3, stride=1, padding=1, key=key)

        self.drop = nn.Dropout(resid_p)

    def __call__(self, x: Array, *, key: PRNGKeyArray) -> Array:
        """Applies 1D temporal convolution and dropout.

        Args:
            x: Input sequence array of shape `(seq_len, in_dim)`.
            key: JAX PRNG key for dropout.

        Returns:
            Projected sequence array of shape `(seq_len, out_dim)`.
        """
        x = self.conv(x.T)

        x = self.drop(x, key=key)

        return x.T

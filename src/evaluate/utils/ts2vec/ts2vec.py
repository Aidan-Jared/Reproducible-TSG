"""JAX/Equinox implementation of the TS2Vec dilated convolutional encoder architecture.

Based on the paper:
    Zhihan Yue, Yujing Wang, Juanyong Duan, Tianmeng Yang, Congrui Huang, Yunfei Tong,
    and Bixiong Xu,
    "TS2Vec: Towards Universal Representation of Time Series,"
    in *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)*, 2022.
    arXiv: https://arxiv.org/abs/2106.10466

Adapted from the official PyTorch implementation:
    https://github.com/zhihanyue/ts2vec
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray


class SamePadConv(eqx.Module):
    """1D convolution preserving exact temporal sequence length for both odd and even receptive fields.

    Attributes:
        conv: Underlying 1D convolution layer (`eqx.nn.Conv1d`).
        remove: Number of trailing timesteps trimmed (`1` if receptive field is even, else `0`).
    """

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
    ) -> None:
        """Initializes the SamePadConv module.

        Args:
            in_channels: Number of input feature channels.
            out_channels: Number of output feature channels.
            kernel_size: Convolution kernel width.
            dilation: Dilation factor applied along the temporal dimension.
            groups: Number of blocked connections from input to output channels.
            key: JAX PRNG key for initializing convolution weights.
        """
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

    def __call__(self, x: Array) -> Array:
        """Applies the same-padded 1D convolution.

        Args:
            x: Input sequence array of shape `(in_channels, seq_len)`.

        Returns:
            Output sequence array of shape `(out_channels, seq_len)`.
        """
        out = self.conv(x)
        if self.remove > 0:
            out = out[:, : -self.remove]
        return out


class ConvBlock(eqx.Module):
    """Pre-activation residual dilated convolution block for TS2Vec.

    Applies `GELU -> SamePadConv -> GELU -> SamePadConv` added to an optional
    1x1 residual projection.

    Attributes:
        conv1: First dilated `SamePadConv` layer.
        conv2: Second dilated `SamePadConv` layer.
        projector: Optional 1x1 `eqx.nn.Conv1d` matching channel dimensions or final block.
    """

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
    ) -> None:
        """Initializes the ConvBlock module.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            kernel_size: Temporal kernel size for both convolutions.
            dilation: Temporal dilation rate.
            final: If `True`, forces a 1x1 residual projection layer even when channels match.
            key: JAX PRNG key split across `conv1`, `conv2`, and `projector`.
        """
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

    def __call__(self, x: Array) -> Array:
        """Executes the residual dilated convolution block.

        Args:
            x: Input sequence array of shape `(in_channels, seq_len)`.

        Returns:
            Output sequence array of shape `(out_channels, seq_len)`.
        """
        res = x if self.projector is None else self.projector(x)

        x = jax.nn.gelu(x, approximate=False)
        x = self.conv1(x)

        x = jax.nn.gelu(x, approximate=False)
        x = self.conv2(x)

        return x + res


class DilatedConvEncoder(eqx.Module):
    """Stack of exponentially dilated `ConvBlock` layers with gradient checkpointing.

    Attributes:
        net: List of `ConvBlock` layers with dilation rates $2^0, 2^1, \\dots, 2^{L-1}$.
    """

    net: list[ConvBlock]

    def __init__(
        self, in_channels: int, channels: list, kernel_size: int, *, key: PRNGKeyArray
    ) -> None:
        """Initializes the DilatedConvEncoder stack.

        Args:
            in_channels: Initial input channel dimension.
            channels: Sequence of output channel widths for each residual block.
            kernel_size: Temporal convolution kernel width.
            key: JAX PRNG key split across all blocks in `channels`.
        """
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

    def __call__(self, x: Array) -> Array:
        """Sequentially applies each gradient-checkpointed `ConvBlock`.

        Args:
            x: Input feature sequence of shape `(in_channels, seq_len)`.

        Returns:
            Encoded feature sequence of shape `(channels[-1], seq_len)`.
        """
        for layer in self.net:
            x = eqx.filter_checkpoint(layer)(x)
        return x


class TS2Encoder(eqx.Module):
    """TS2Vec contextual time-series representation encoder (Yue et al., 2022).

    Handles missing (`NaN`) values via zero-masking, projects raw features into hidden space,
    applies random timestamp masking (`binomial` during training, `all_true` during inference),
    and extracts multi-scale contextual representations via a dilated residual CNN.

    Attributes:
        input_fc: Pointwise linear projection mapping `input_dims -> hidden_dims`.
        feature_extractor: `DilatedConvEncoder` stack ending at `output_dims`.
        dropout: Dropout layer (`p=0.1`) applied to final contextual representations.
        mask_mode: Default timestamp masking strategy (`"binomial"` or `"all_true"`).
        inference: Flag forcing `"all_true"` masking and disabling dropout during evaluation.
    """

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
    ) -> None:
        """Initializes the TS2Encoder module.

        Args:
            input_dims: Number of input time-series variables/channels.
            output_dims: Output representation dimensionality per timestep.
            hidden_dims: Intermediate channel width across dilated convolution blocks.
            depth: Number of hidden `ConvBlock` layers preceding the final `output_dims` block.
            mask_mode: Default timestamp masking mode (`"binomial"` or `"all_true"`).
            key: JAX PRNG key for initializing linear and convolutional layers.
        """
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

    def __call__(
        self, x: Array, mask: str | None = None, *, key: PRNGKeyArray
    ) -> Array:
        """Encodes a single multivariate time series into contextual representations.

        Args:
            x: Input time series of shape `(seq_len, input_dims)` (may contain `NaN` entries).
            mask: Optional override for timestamp masking (`"binomial"` or `"all_true"`).
            key: JAX PRNG key for Bernoulli timestamp masking and dropout.

        Returns:
            Contextual timestep representations of shape `(seq_len, output_dims)`.
        """
        valid = ~jnp.any(jnp.isnan(x), axis=-1)
        x = jnp.where(valid[:, None], x, 0.0)
        x = jax.vmap(self.input_fc)(x)

        subkey1, subkey2 = jax.random.split(key)

        if mask is None:
            mask = "all_true" if self.inference else self.mask_mode
        if mask == "binomial":
            m = jax.random.bernoulli(subkey1, p=0.5, shape=(x.shape[0],))
        elif mask == "all_true":
            m = jnp.ones(x.shape[0], dtype=jnp.bool_)

        m = m & valid

        x = jnp.where(m[:, None], x, 0.0)

        x = self.feature_extractor(x.T)
        return self.dropout(x, key=subkey2).T

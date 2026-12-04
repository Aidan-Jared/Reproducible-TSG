"""JAX/Equinox implementation of Diffusion-TS (Interpretable Diffusion for Time Series Generation).

Based on the paper:
    Xinyu Yuan and Yan Qiao,
    "Diffusion-TS: Interpretable Diffusion for General Time Series Generation,"
    in *International Conference on Learning Representations (ICLR)*, 2024.
    arXiv: https://arxiv.org/abs/2403.01742

Adapted from the official PyTorch implementation:
    https://github.com/Y-debug-sys/Diffusion-TS
"""

import math
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from einops import rearrange, reduce, repeat
from equinox import nn
from jaxtyping import Array, PRNGKeyArray, PyTree

from .model_utils import AdaLayerNorm, Conv_MLP, LearnablePosEncoding, series_decomp


class TrendBlock(eqx.Module):
    """Polynomial trend synthesis block from Diffusion-TS (Yuan & Qiao, 2024).

    Projects hidden representations onto a fixed low-degree polynomial basis
    $(t, t^2, t^3)$ over normalized time steps to produce smooth interpretable trends.

    Attributes:
        conv1: Temporal 1D convolution mapping `in_dim` time steps to `trend_poly=3` coefficients.
        conv2: Feature 1D convolution mapping `in_feat` channels to `out_feat` channels.
        poly_space: Fixed polynomial basis matrix of shape `(3, out_dim)`.
        act: Activation function applied after `conv1`.
    """

    conv1: nn.Conv1d
    conv2: nn.Conv1d
    poly_space: Array
    act: Callable = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        in_feat: int,
        out_feat: int,
        act: Callable,
        *,
        key: PRNGKeyArray,
    ):
        """Initializes the TrendBlock module.

        Args:
            in_dim: Input temporal sequence length (`seq_len`).
            out_dim: Output temporal sequence length (`seq_len`).
            in_feat: Input embedding/feature dimension (`d_model`).
            out_feat: Output time-series feature dimension (`n_feat`).
            act: Activation callable (e.g., `jax.nn.gelu`).
            key: JAX PRNG key for initializing convolutional layers.
        """
        trend_poly = 3
        k1, k2 = jax.random.split(key)
        self.conv1 = nn.Conv1d(
            in_channels=in_dim,
            out_channels=trend_poly,
            kernel_size=3,
            padding=1,
            key=k1,
        )
        self.conv2 = nn.Conv1d(
            in_channels=in_feat,
            out_channels=out_feat,
            kernel_size=3,
            padding=1,
            stride=1,
            key=k2,
        )

        self.act = act

        lin_space = jnp.arange(1, out_dim + 1, 1) / (out_dim + 1)

        self.poly_space = jax.lax.stop_gradient(
            jnp.stack([lin_space ** float(p + 1) for p in range(trend_poly)], axis=0)
        )

    def __call__(self, x: Array) -> Array:
        """Synthesizes the polynomial trend component from decoder representations.

        Args:
            x: Input sequence array of shape `(in_dim, in_feat)`.

        Returns:
            Synthesized trend array of shape `(out_dim, out_feat)`.
        """
        x = self.conv1(x)
        x = self.act(x).T
        x = self.conv2(x)  # .T
        trend_vals = jnp.matmul(x, jax.lax.stop_gradient(self.poly_space))
        return trend_vals.T


class MovingBlock(eqx.Module):
    """Adaptive moving-average series decomposition wrapper.

    Attributes:
        decomp: `series_decomp` instance configured with kernel size `clamp(out_dim // 4, 4, 24)`.
    """

    decomp: series_decomp

    def __init__(self, out_dim: int):
        """Initializes the MovingBlock module.

        Args:
            out_dim: Temporal sequence length used to compute the moving average window.
        """
        size = max(min(int(out_dim / 4), 24), 4)

        self.decomp = series_decomp(size)

    def __call__(self, x: Array) -> tuple[Array, Array]:
        """Splits `x` into seasonal residual and moving-average trend components.

        Args:
            x: Input sequence array of shape `(seq_len, feat_dim)`.

        Returns:
            Tuple `(seasonal, trend_vals)` each of shape `(seq_len, feat_dim)`.
        """
        x, trend_vals = self.decomp(x)
        return x, trend_vals


class FourierLayer(eqx.Module):
    """Fourier-based seasonal synthesis layer selecting dominant top-k frequency modes.

    Transforms inputs via real FFT, retains the `int(factor * log(L))` highest-magnitude
    frequencies per channel, and reconstructs periodic components via inverse cosine synthesis.

    Attributes:
        d_model: Model embedding dimension.
        low_freq: Lowest frequency bin index retained (skips DC component when `1`).
        factor: Multiplier scaling the number of selected top-k frequency components.
    """

    d_model: int = eqx.field(static=True)
    low_freq: int = eqx.field(static=True)
    factor: int = eqx.field(static=True)

    def __init__(self, d_model: int, low_freq: int = 1, factor: int = 1):
        """Initializes the FourierLayer module.

        Args:
            d_model: Embedding dimension of the sequence.
            low_freq: Starting frequency bin index (default `1` excludes DC offset).
            factor: Logarithmic scaling factor for top-k frequency selection.
        """
        self.d_model = d_model
        self.low_freq = low_freq
        self.factor = factor

    def topk(self, x_freq: Array) -> tuple[Array, tuple[Array, Array]]:
        """Selects the top-k highest-amplitude Fourier coefficients per feature channel.

        Args:
            x_freq: Complex FFT spectrum of shape `(num_freqs, d_model)`.

        Returns:
            A 2-tuple `(top_x_freq, (row_idx, col_idx))` containing the filtered spectrum
            of shape `(k, d_model)` and its 2D gather indices.
        """
        l = x_freq.shape[0]
        topk = int(self.factor * math.log(l))
        _, idx = jnp.top_k(jnp.abs(x_freq), topk, axis=0, mode="largest", sorted=True)

        col_idx = jnp.arange(x_freq.shape[1])[None, :]

        x_freq = x_freq[idx, col_idx]

        return x_freq, (idx, col_idx)

    def extrapolate(self, x_freq: Array, f: Array, t: int) -> Array:
        """Reconstructs time-domain periodic signals from selected complex Fourier modes.

        Args:
            x_freq: Selected complex Fourier coefficients of shape `(k, d_model)`.
            f: Corresponding normalized frequencies of shape `(k, 1, d_model)`.
            t: Target temporal sequence length.

        Returns:
            Synthesized seasonal time-domain signal of shape `(t, d_model)`.
        """
        x_freq = jnp.concatenate([x_freq, x_freq.conj()], axis=0)
        f = jnp.concatenate([f, -f], axis=0)
        t_a = rearrange(jnp.arange(t, dtype=jnp.float32), "t -> () t ()")

        amp = rearrange(jnp.abs(x_freq), "f d -> f () d")
        phase = rearrange(jnp.angle(x_freq), "f d -> f () d")

        x_time = amp * jnp.cos(2 * jnp.pi * f * t_a + phase)

        return reduce(x_time, "f t d -> t d", "sum")

    def __call__(self, x: Array) -> Array:
        """Extracts dominant periodic components from `x` via FFT filtering.

        Args:
            x: Input sequence array of shape `(seq_len, d_model)`.

        Returns:
            Seasonal component array of shape `(seq_len, d_model)`.
        """
        t, d = x.shape
        x_freq = jnp.fft.rfft(x, axis=0)

        if t % 2 == 0:
            x_freq = x_freq[self.low_freq : -1]
            f = jnp.fft.rfftfreq(t)[self.low_freq : -1]
        else:
            x_freq = x_freq[self.low_freq :]
            f = jnp.fft.rfftfreq(t)[self.low_freq :]

        x_freq, idx = self.topk(x_freq)

        f = repeat(f, "f -> f d", d=x_freq.shape[1])
        f = rearrange(f[idx], "f d -> f () d")

        return self.extrapolate(x_freq, f, t)


class SeasonBlock(eqx.Module):
    """Fixed harmonic Fourier basis seasonal synthesis block.

    Projects sequence activations onto precomputed sine and cosine harmonics via a 1x1 convolution.

    Attributes:
        season: 1x1 `nn.Conv1d` mapping temporal channels to harmonic coefficients.
        poly_space: Fixed sine/cosine basis matrix of shape `(season_poly, out_dim)`.
    """

    season: nn.Conv1d
    poly_space: Array

    def __init__(
        self, in_dim: int, out_dim: int, factor: int = 1, *, key: PRNGKeyArray
    ):
        """Initializes the SeasonBlock module.

        Args:
            in_dim: Input temporal sequence length.
            out_dim: Output temporal sequence length.
            factor: Multiplier controlling the number of Fourier harmonics.
            key: JAX PRNG key for initializing the 1x1 convolution.
        """
        season_poly = factor * min(32, int(out_dim // 2))

        self.season = nn.Conv1d(
            in_channels=in_dim,
            out_channels=season_poly,
            kernel_size=1,
            padding=0,
            key=key,
        )

        fourier_space = jnp.arange(0, out_dim, 1) / out_dim

        p1, p2 = (
            (season_poly // 2, season_poly // 2)
            if season_poly % 2 == 0
            else (season_poly // 2, season_poly // 2 + 1)
        )

        s1 = jnp.stack(
            [jnp.cos(2 * jnp.pi * p * fourier_space) for p in range(1, p1 + 1)], axis=0
        )
        s2 = jnp.stack(
            [jnp.sin(2 * jnp.pi * p * fourier_space) for p in range(1, p2 + 1)], axis=0
        )

        self.poly_space = jax.lax.stop_gradient(jnp.concat([s1, s2]))

    def __call__(self, input: Array):
        """Synthesizes seasonal signals using fixed sine/cosine basis functions.

        Args:
            input: Input sequence array of shape `(in_dim, feat_dim)`.

        Returns:
            Seasonal signal array of shape `(out_dim, feat_dim)`.
        """
        x = self.season(input)
        season_val = jnp.matmul(
            jnp.transpose(x, (0, 1)), jax.lax.stop_gradient(self.poly_space)
        )

        return jnp.transpose(season_val, (0, 1))


class FullAttention(eqx.Module):
    """Multi-head scaled dot-product self-attention returning both output and mean attention weights.

    Attributes:
        key: Linear projection for attention keys.
        query: Linear projection for attention queries.
        value: Linear projection for attention values.
        attn_drop: Dropout layer applied to attention weights.
        resid_drop: Dropout layer applied to the output projection.
        proj: Output linear projection layer.
        n_head: Number of parallel attention heads.
        inference: Flag controlling dropout behavior.
    """

    key: nn.Linear
    query: nn.Linear
    value: nn.Linear
    attn_drop: nn.Dropout
    resid_drop: nn.Dropout
    proj: nn.Linear
    n_head: int = eqx.field(static=True)
    inference: bool

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        attn_p: float = 0.1,
        resid_p: float = 0.1,
        *,
        key: PRNGKeyArray,
    ):
        """Initializes the FullAttention module.

        Args:
            n_embd: Total token embedding dimension.
            n_head: Number of attention heads.
            attn_p: Dropout probability applied to attention weights.
            resid_p: Dropout probability applied to the output projection.
            key: JAX PRNG key for initializing linear layers.
        """
        self.inference = False
        keys = jax.random.split(key, 4)
        self.key = nn.Linear(n_embd, n_embd, key=keys[0])
        self.query = nn.Linear(n_embd, n_embd, key=keys[1])
        self.value = nn.Linear(n_embd, n_embd, key=keys[2])

        self.attn_drop = nn.Dropout(attn_p)
        self.resid_drop = nn.Dropout(resid_p)

        self.proj = nn.Linear(n_embd, n_embd, key=keys[3])

        self.n_head = n_head

    def __call__(self, x: Array, *, key: PRNGKeyArray) -> tuple[Array, Array]:
        """Computes multi-head self-attention.

        Args:
            x: Input sequence array of shape `(seq_len, n_embd)`.
            key: JAX PRNG key split between attention and residual dropout.

        Returns:
            A 2-tuple `(y, att)` where `y` is the attended output of shape `(seq_len, n_embd)`
            and `att` is the head-averaged attention matrix of shape `(seq_len, seq_len)`.
        """
        k1, k2 = jax.random.split(key)
        T, C = x.shape

        k = jnp.transpose(
            jnp.reshape(
                jax.vmap(self.key)(x), shape=(T, self.n_head, C // self.n_head)
            ),
            (1, 0, 2),
        )
        q = jnp.transpose(
            jnp.reshape(
                jax.vmap(self.query)(x), shape=(T, self.n_head, C // self.n_head)
            ),
            (1, 0, 2),
        )
        v = jnp.transpose(
            jnp.reshape(
                jax.vmap(self.value)(x), shape=(T, self.n_head, C // self.n_head)
            ),
            (1, 0, 2),
        )

        att = q @ jnp.transpose(k, (0, 2, 1)) * (1.0 / jnp.sqrt(k.shape[-1]))

        att = jax.nn.softmax(att, axis=-1)

        att = self.attn_drop(att, key=k1, inference=self.inference)

        y = att @ v

        y = jnp.reshape(jnp.transpose(y, (1, 0, 2)), (T, C))
        att = att.mean(0, keepdims=False)

        y = self.resid_drop(jax.vmap(self.proj)(y), key=k2, inference=self.inference)

        return y, att


class CrossAttention(eqx.Module):
    """Multi-head cross-attention attending from decoder queries to encoder keys/values.

    Attributes:
        key: Linear projection mapping `condition_embd` to `n_embd` keys.
        query: Linear projection mapping `n_embd` queries.
        value: Linear projection mapping `condition_embd` to `n_embd` values.
        attn_drop: Dropout layer applied to cross-attention weights.
        resid_drop: Dropout layer applied to the output projection.
        proj: Output linear projection layer.
        n_head: Number of parallel attention heads.
        inference: Flag controlling dropout behavior.
    """

    key: nn.Linear
    query: nn.Linear
    value: nn.Linear
    attn_drop: nn.Dropout
    resid_drop: nn.Dropout
    proj: nn.Linear
    n_head: int = eqx.field(static=True)
    inference: bool

    def __init__(
        self,
        n_embd: int,
        condition_embd: int,
        n_head: int,
        attn_p: float = 0.1,
        resid_p: float = 0.1,
        *,
        key: PRNGKeyArray,
    ):
        """Initializes the CrossAttention module.

        Args:
            n_embd: Decoder query/output embedding dimension.
            condition_embd: Encoder conditioning embedding dimension.
            n_head: Number of attention heads.
            attn_p: Dropout probability applied to attention weights.
            resid_p: Dropout probability applied to output projection.
            key: JAX PRNG key for initializing linear layers.
        """
        self.inference = False
        keys = jax.random.split(key, 4)
        self.key = nn.Linear(condition_embd, n_embd, key=keys[0])
        self.query = nn.Linear(n_embd, n_embd, key=keys[1])
        self.value = nn.Linear(condition_embd, n_embd, key=keys[2])

        self.attn_drop = nn.Dropout(attn_p)
        self.resid_drop = nn.Dropout(resid_p)

        self.proj = nn.Linear(n_embd, n_embd, key=keys[3])

        self.n_head = n_head

    def __call__(
        self, x: Array, encoder_output: Array, *, key: PRNGKeyArray
    ) -> tuple[Array, Array]:
        """Computes multi-head cross-attention between `x` and `encoder_output`.

        Args:
            x: Decoder query sequence of shape `(T, n_embd)`.
            encoder_output: Encoder conditioning sequence of shape `(T_E, condition_embd)`.
            key: JAX PRNG key split between attention and residual dropout.

        Returns:
            A 2-tuple `(y, att)` where `y` has shape `(T, n_embd)` and `att` is the
            head-averaged cross-attention matrix of shape `(T, T_E)`.
        """
        k1, k2 = jax.random.split(key)

        T, C = x.shape
        T_E, _ = encoder_output.shape

        k = jnp.transpose(
            jnp.reshape(
                jax.vmap(self.key)(encoder_output),
                shape=(T_E, self.n_head, C // self.n_head),
            ),
            (1, 0, 2),
        )
        q = jnp.transpose(
            jnp.reshape(
                jax.vmap(self.query)(x), shape=(T, self.n_head, C // self.n_head)
            ),
            (1, 0, 2),
        )
        v = jnp.transpose(
            jnp.reshape(
                jax.vmap(self.value)(encoder_output),
                shape=(T_E, self.n_head, C // self.n_head),
            ),
            (1, 0, 2),
        )
        att = q @ jnp.transpose(k, (0, 2, 1)) * (1.0 / jnp.sqrt(k.shape[-1]))

        att = jax.nn.softmax(att, axis=-1)

        att = self.attn_drop(att, key=k1, inference=self.inference)

        y = att @ v

        y = jnp.reshape(jnp.transpose(y, (1, 0, 2)), (T, C))
        att = att.mean(0, keepdims=False)

        y = self.resid_drop(jax.vmap(self.proj)(y), key=k2, inference=self.inference)

        return y, att


class EncoderBlock(eqx.Module):
    """Timestep-conditioned Transformer encoder block using AdaLayerNorm.

    Attributes:
        attn: Multi-head self-attention layer.
        ln1: `AdaLayerNorm` modulated by diffusion timestep `t`.
        ln2: Standard `nn.LayerNorm` preceding the feed-forward MLP.
        fc1: MLP expansion linear layer.
        fc2: MLP contraction linear layer.
        drop: Residual dropout layer.
    """

    attn: FullAttention
    ln1: AdaLayerNorm
    ln2: nn.LayerNorm
    fc1: nn.Linear
    fc2: nn.Linear
    drop: nn.Dropout

    def __init__(
        self,
        n_emb: int = 1024,
        n_head: int = 16,
        attn_p: float = 0.1,
        resid_p: float = 0.1,
        mlp_times: int = 4,
        *,
        key: PRNGKeyArray,
    ):
        """Initializes the EncoderBlock module.

        Args:
            n_emb: Token embedding dimension.
            n_head: Number of self-attention heads.
            attn_p: Attention dropout probability.
            resid_p: Residual dropout probability.
            mlp_times: Hidden expansion multiplier for the feed-forward network.
            key: JAX PRNG key for initializing sub-layers.
        """
        keys = jax.random.split(key, 4)
        self.ln1 = AdaLayerNorm(n_emb, key=keys[0])

        self.ln2 = nn.LayerNorm(n_emb, use_weight=True, use_bias=True)

        self.attn = FullAttention(n_emb, n_head, attn_p, resid_p, key=keys[1])

        self.fc1 = nn.Linear(n_emb, mlp_times * n_emb, key=keys[2])
        self.fc2 = nn.Linear(mlp_times * n_emb, n_emb, key=keys[3])
        self.drop = nn.Dropout(resid_p)

    def __call__(
        self,
        x: Array,
        timestep: Array,
        label_emb: Array | None = None,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Array, Array]:
        """Forward pass through AdaLN self-attention and GELU MLP with residual connections.

        Args:
            x: Input sequence array of shape `(seq_len, n_emb)`.
            timestep: Diffusion timestep `t`.
            label_emb: Optional class/condition embedding.
            key: JAX PRNG key split between attention and MLP dropout.

        Returns:
            A 2-tuple `(out, att)` containing the updated sequence of shape `(seq_len, n_emb)`
            and attention weights of shape `(seq_len, seq_len)`.
        """
        k1, k2 = jax.random.split(key)
        a, att = self.attn(self.ln1(x, timestep, label_emb), key=k1)
        out = x + a

        x = jax.vmap(self.ln2)(out)
        x = jax.vmap(self.fc1)(x)
        x = jax.nn.gelu(x)
        x = jax.vmap(self.fc2)(x)
        x = self.drop(x, key=k2)

        return x + out, att


class Encoder(eqx.Module):
    """Stack of `EncoderBlock` layers scanned efficiently via `jax.lax.scan`.

    Attributes:
        blocks: Vectorized PyTree of `EncoderBlock` parameters across `n_layers`.
        inference: Flag controlling inference mode behavior.
    """

    blocks: PyTree[EncoderBlock]
    inference: bool

    def __init__(
        self,
        n_layers: int = 14,
        n_emb: int = 1024,
        n_head: int = 16,
        attn_p: float = 0.0,
        resid_p: float = 0.0,
        mlp_times: int = 4,
        *,
        key: PRNGKeyArray,
    ):
        """Initializes the vectorized Encoder stack.

        Args:
            n_layers: Number of stacked encoder blocks.
            n_emb: Token embedding dimension.
            n_head: Number of self-attention heads.
            attn_p: Attention dropout probability.
            resid_p: Residual dropout probability.
            mlp_times: MLP hidden expansion factor.
            key: JAX PRNG key split across `n_layers`.
        """
        keys = jax.random.split(key, n_layers)
        make_block = lambda k: EncoderBlock(
            n_emb, n_head, attn_p, resid_p, mlp_times, key=k
        )

        self.blocks = eqx.filter_vmap(make_block)(keys)
        self.inference = False

    def __call__(
        self, x: Array, t: Array, label_emb: Array | None = None, *, key: PRNGKeyArray
    ):
        """Sequentially scans input tokens through all `n_layers` encoder blocks.

        Args:
            x: Input sequence array of shape `(seq_len, n_emb)`.
            t: Diffusion timestep `t`.
            label_emb: Optional conditioning embedding.
            key: JAX PRNG key folded per layer index.

        Returns:
            Encoded sequence array of shape `(seq_len, n_emb)`.
        """
        params, static = eqx.partition(self.blocks, eqx.is_array)

        def f(carry, _params):
            _x, k, iter = carry
            block = eqx.combine(_params, static)
            return (
                block(_x, t, label_emb, key=k)[0],
                jax.random.fold_in(k, iter),
                iter + 1,
            ), None

        (out, _, _), _ = jax.lax.scan(
            f,
            (x, key, 0),
            params,
        )

        return out


class DecoderBlock(eqx.Module):
    """Interpretable decomposition decoder block from Diffusion-TS (Yuan & Qiao, 2024).

    Combines AdaLN self-attention, encoder-decoder cross-attention, parallel polynomial
    `TrendBlock` and `FourierLayer` seasonal branches, a residual MLP, and mean extraction.

    Attributes:
        ln1: `AdaLayerNorm` preceding self-attention.
        ln2: `nn.LayerNorm` preceding the feed-forward MLP.
        ln3: `AdaLayerNorm` preceding cross-attention.
        attn1: Multi-head self-attention layer.
        attn2: Multi-head cross-attention layer attending to encoder states.
        trend: `TrendBlock` extracting smooth polynomial trend residuals.
        seasonal: `FourierLayer` extracting dominant periodic components.
        fc1: MLP expansion linear layer.
        fc2: MLP contraction linear layer.
        drop: Residual dropout layer.
        proj: 1D convolution splitting sequence channels into trend and seasonal branches.
        linear: Linear projection mapping block temporal mean to feature space.
        inference: Flag controlling inference mode behavior.
    """

    ln1: AdaLayerNorm
    ln2: nn.LayerNorm
    ln3: AdaLayerNorm
    attn1: FullAttention
    attn2: CrossAttention
    trend: TrendBlock
    seasonal: FourierLayer
    fc1: nn.Linear
    fc2: nn.Linear
    drop: nn.Dropout
    proj: nn.Conv1d
    linear: nn.Linear

    inference: bool

    def __init__(
        self,
        n_channel: int,
        n_feat: int,
        n_embd: int = 1024,
        n_head: int = 16,
        attn_p: float = 0.1,
        resid_p: float = 0.1,
        mlp_hidden_times: int = 4,
        condition_dim: int = 1024,
        *,
        key: PRNGKeyArray,
    ):
        """Initializes the DecoderBlock module.

        Args:
            n_channel: Temporal sequence length (`seq_len`).
            n_feat: Number of output time-series features/variables.
            n_embd: Token embedding dimension.
            n_head: Number of attention heads.
            attn_p: Attention dropout probability.
            resid_p: Residual dropout probability.
            mlp_hidden_times: MLP hidden expansion factor.
            condition_dim: Encoder conditioning embedding dimension.
            key: JAX PRNG key for initializing sub-layers.
        """
        keys = jax.random.split(key, 9)
        self.inference = False
        self.ln1 = AdaLayerNorm(n_embd, key=keys[0])
        self.ln2 = nn.LayerNorm(n_embd, use_weight=True, use_bias=True)
        self.attn1 = FullAttention(n_embd, n_head, attn_p, resid_p, key=keys[1])

        self.attn2 = CrossAttention(
            n_embd, condition_dim, n_head, attn_p, resid_p, key=keys[2]
        )

        self.ln3 = AdaLayerNorm(n_embd, key=keys[3])

        self.trend = TrendBlock(
            n_channel, n_channel, n_embd, n_feat, act=jax.nn.gelu, key=keys[4]
        )

        self.seasonal = FourierLayer(d_model=n_embd)

        self.fc1 = nn.Linear(n_embd, mlp_hidden_times * n_embd, key=keys[5])
        self.fc2 = nn.Linear(mlp_hidden_times * n_embd, n_embd, key=keys[6])
        self.drop = nn.Dropout(resid_p)

        self.proj = nn.Conv1d(n_channel, n_channel * 2, 1, key=keys[7])
        self.linear = nn.Linear(n_embd, n_feat, key=keys[8])

    def __call__(
        self,
        x: Array,
        encoder_output: Array,
        timestep: Array,
        label_emb: Array | None = None,
        *,
        key: PRNGKeyArray,
    ):
        """Executes one interpretable decoder layer step.

        Args:
            x: Decoder hidden sequence of shape `(seq_len, n_embd)`.
            encoder_output: Conditioning sequence from `Encoder` of shape `(seq_len, condition_dim)`.
            timestep: Diffusion timestep `t`.
            label_emb: Optional class/condition embedding.
            key: JAX PRNG key split across attention and MLP dropout.

        Returns:
            A 4-tuple `(x_centered, mean_feat, trend, season)` containing:
                - `x_centered`: Mean-centered hidden states of shape `(seq_len, n_embd)`.
                - `mean_feat`: Projected temporal mean of shape `(n_feat,)`.
                - `trend`: Layer trend estimate of shape `(seq_len, n_feat)`.
                - `season`: Layer seasonal estimate in embedding space of shape `(seq_len, n_embd)`.
        """
        k1, k2, k3 = jax.random.split(key, 3)

        a = self.ln1(x, timestep, label_emb)

        a, _ = self.attn1(a, key=k1)

        x = x + a

        a = self.ln3(x, timestep)

        a, _ = self.attn2(a, encoder_output, key=k2)

        x = x + a

        x1, x2 = jnp.array_split(self.proj(x), 2, axis=0)

        trend = self.trend(x1)
        season = self.seasonal(x2)

        out = jax.vmap(self.ln2)(x)

        out = jax.vmap(self.fc1)(out)
        out = jax.nn.gelu(out)
        out = jax.vmap(self.fc2)(out)
        out = self.drop(out, key=k3)

        x = x + out

        m = jnp.mean(x, axis=0, keepdims=False)

        return x - m, self.linear(m), trend, season


class Decoder(eqx.Module):
    """Stack of `DecoderBlock` layers accumulating trend, seasonal, and mean components.

    Attributes:
        blocks: Vectorized PyTree of `DecoderBlock` parameters across `n_layer`.
        inference: Flag controlling inference mode behavior.
        d_model: Hidden embedding dimension (`n_embd`).
        n_feat: Output feature dimension.
        n_layer: Number of stacked decoder layers.
    """

    blocks: PyTree[EncoderBlock]
    inference: bool
    d_model: int = eqx.field(static=True)
    n_feat: int = eqx.field(static=True)
    n_layer: int = eqx.field(static=True)

    def __init__(
        self,
        n_channel: int,
        n_feat: int,
        n_embd: int = 1024,
        n_head: int = 16,
        n_layer: int = 10,
        attn_p: float = 0.1,
        resid_p: float = 0.1,
        mlp_times: int = 4,
        condition_dim: int = 512,
        *,
        key: PRNGKeyArray,
    ):
        """Initializes the vectorized Decoder stack.

        Args:
            n_channel: Temporal sequence length (`seq_len`).
            n_feat: Number of output time-series features.
            n_embd: Token embedding dimension.
            n_head: Number of attention heads.
            n_layer: Number of stacked decoder layers.
            attn_p: Attention dropout probability.
            resid_p: Residual dropout probability.
            mlp_times: MLP hidden expansion factor.
            condition_dim: Encoder conditioning embedding dimension.
            key: JAX PRNG key split across `n_layer`.
        """
        self.inference = False
        self.d_model = n_embd
        self.n_feat = n_feat
        self.n_layer = n_layer

        keys = jax.random.split(key, n_layer)
        make_block = lambda k: DecoderBlock(
            n_channel,
            n_feat,
            n_embd,
            n_head,
            attn_p,
            resid_p,
            mlp_times,
            condition_dim,
            key=k,
        )

        self.blocks = eqx.filter_vmap(make_block)(keys)

    def __call__(
        self,
        x: Array,
        t: Array,
        enc: Array,
        label_emb: Array | None = None,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Array, Array, Array, Array]:
        """Scans decoder inputs through all layers while summing trend and seasonal outputs.

        Args:
            x: Initial decoder sequence of shape `(seq_len, d_model)`.
            t: Diffusion timestep `t`.
            enc: Encoder output sequence of shape `(seq_len, condition_dim)`.
            label_emb: Optional class/condition embedding.
            key: JAX PRNG key folded per layer index.

        Returns:
            A 4-tuple `(x, mean, trend, season)` containing:
                - `x`: Final residual hidden sequence of shape `(seq_len, d_model)`.
                - `mean`: Per-layer extracted means of shape `(n_layer, n_feat)`.
                - `trend`: Summed polynomial trend across layers of shape `(seq_len, n_feat)`.
                - `season`: Summed seasonal embeddings across layers of shape `(seq_len, d_model)`.
        """
        c = x.shape[0]

        season = jnp.zeros((c, self.d_model), dtype=jnp.float32)
        trend = jnp.zeros((c, self.n_feat), dtype=jnp.float32)
        mean = jnp.zeros((self.n_layer, self.n_feat))

        params, static = eqx.partition(self.blocks, eqx.is_array)

        def f(carry, _params):
            _x, _trend, _season, _mean, k, iter = carry
            block = eqx.combine(_params, static)
            _x, res_mean, res_trend, res_season = block(_x, enc, t, label_emb, key=k)

            _mean = _mean.at[iter].set(res_mean)

            return (
                _x,
                _trend + res_trend,
                _season + res_season,
                _mean,
                jax.random.fold_in(key, iter),
                iter + 1,
            ), None

        (x, trend, season, mean, _, _), _ = jax.lax.scan(
            f, (x, trend, season, mean, key, 0), params
        )
        return x, mean, trend, season


class Transformer(eqx.Module):
    """Encoder-decoder denoising backbone for Diffusion-TS (Yuan & Qiao, 2024).

    Predicts clean time series $x_0$ from noisy inputs $x_t$ at timestep $t$ by
    explicitly disentangling trend, seasonal/Fourier, and residual error components.

    Attributes:
        emb: Input 1D convolutional embedding layer (`n_feat -> n_embd`).
        inverse: Output 1D convolutional projection (`n_embd -> n_feat`).
        combine_s: Circular 1D convolution projecting accumulated seasonal embeddings to `n_feat`.
        combine_m: 1x1 convolution combining layer-wise means across `n_layer_dec`.
        encoder: `Encoder` stack encoding noisy sequence representations.
        pos_enc: Learnable positional encoding for encoder inputs.
        decoder: Interpretable `Decoder` stack disentangling trend and seasonality.
        pos_dec: Learnable positional encoding for decoder inputs.
        inference: Flag controlling inference mode behavior.
    """

    emb: Conv_MLP
    inverse: Conv_MLP
    combine_s: nn.Conv1d
    combine_m: nn.Conv1d
    encoder: Encoder
    pos_enc: LearnablePosEncoding
    decoder: Decoder
    pos_dec: LearnablePosEncoding

    inference: bool

    def __init__(
        self,
        n_feat: int,
        n_channel: int,
        n_layer_enc: int = 5,
        n_layer_dec: int = 14,
        n_embd: int = 1024,
        n_heads: int = 16,
        attn_p: float = 0.1,
        resid_p: float = 0.1,
        mlp_times: int = 4,
        max_len: int = 2048,
        conv_params: list | None = None,
        *,
        key: PRNGKeyArray,
        **kwargs,
    ):
        """Initializes the Diffusion-TS Transformer denoising network.

        Args:
            n_feat: Number of time-series features/channels.
            n_channel: Temporal sequence length (`seq_len`).
            n_layer_enc: Number of encoder layers.
            n_layer_dec: Number of decoder layers.
            n_embd: Hidden embedding dimension.
            n_heads: Number of attention heads.
            attn_p: Attention dropout probability.
            resid_p: Residual dropout probability.
            mlp_times: MLP hidden expansion factor.
            max_len: Maximum sequence length for positional encodings.
            conv_params: Optional `[kernel_size, padding]` for `combine_s`. Defaults to
                `[1, 0]` for small sequences (`n_feat < 32 and n_channel < 64`) else `[5, 2]`.
            key: JAX PRNG key for initializing all sub-modules.
            **kwargs: Additional ignored keyword arguments.
        """
        keys = jax.random.split(key, 8)

        self.emb = Conv_MLP(n_feat, n_embd, resid_p=resid_p, key=keys[0])
        self.inverse = Conv_MLP(n_embd, n_feat, resid_p=resid_p, key=keys[1])

        if conv_params is None or conv_params[0] is None:
            if n_feat < 32 and n_channel < 64:
                kernel_size, padding = 1, 0
            else:
                kernel_size, padding = 5, 2
        else:
            kernel_size, padding = conv_params[0], conv_params[1]

        self.combine_s = nn.Conv1d(
            n_embd,
            n_feat,
            kernel_size,
            stride=1,
            padding=padding,
            padding_mode="circular",
            use_bias=False,
            key=keys[2],
        )
        self.combine_m = nn.Conv1d(
            n_layer_dec,
            1,
            kernel_size=1,
            stride=1,
            padding=0,
            padding_mode="circular",
            use_bias=False,
            key=keys[3],
        )

        self.encoder = Encoder(
            n_layer_enc, n_embd, n_heads, attn_p, resid_p, mlp_times, key=keys[4]
        )
        self.pos_enc = LearnablePosEncoding(
            n_embd, dropout=resid_p, max_len=max_len, key=keys[5]
        )

        self.decoder = Decoder(
            n_channel=n_channel,
            n_feat=n_feat,
            n_embd=n_embd,
            n_head=n_heads,
            n_layer=n_layer_dec,
            attn_p=attn_p,
            resid_p=resid_p,
            mlp_times=mlp_times,
            condition_dim=n_embd,
            key=keys[6],
        )
        self.pos_dec = LearnablePosEncoding(
            n_embd, dropout=resid_p, max_len=max_len, key=keys[7]
        )
        self.inference = False

    def __call__(
        self,
        x: Array,
        t: Array,
        return_res: bool = False,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Array, Array] | tuple[Array, Array, Array]:
        """Denoises a noisy time series `x` at diffusion step `t` into trend and seasonal parts.

        Args:
            x: Noisy input sequence of shape `(seq_len, n_feat)`.
            t: Diffusion timestep `t`.
            return_res: If `True`, returns `(trend, season_error, centered_residual)` separately.
            key: JAX PRNG key for dropout layers.

        Returns:
            If `return_res` is `True`, a 3-tuple `(trend, season_error, res - res_m)`.
            Otherwise, a 2-tuple `(trend, season_error + res - res_m)`, each of shape
            `(seq_len, n_feat)`.
        """
        keys = jax.random.split(key, 6)
        emb = self.emb(x, key=keys[0])

        inp_enc = self.pos_enc(emb, key=keys[1])

        enc_cond = self.encoder(inp_enc, t, key=keys[2])

        inp_dec = self.pos_dec(emb, key=keys[3])

        output, mean, trend, season = self.decoder(inp_dec, t, enc_cond, key=keys[4])

        res = self.inverse(output, key=keys[5])

        res_m = jnp.mean(res, axis=0, keepdims=True)

        season_error = self.combine_s(season.T).T

        trend = self.combine_m(mean) + res_m + trend

        if return_res:
            return trend, season_error, res - res_m

        return trend, season_error + res - res_m


class DiffusionTS(eqx.Module):
    """Denoising Diffusion Probabilistic Model (DDPM) for time series (Yuan & Qiao, 2024).

    Uses a cosine variance schedule (`cosine_beta`), $x_0$-prediction parameterization with
    interpretable trend-seasonality decomposition, and reverse DDPM sampling clipped to `[-1, 1]`.

    Attributes:
        model: `Transformer` denoising backbone predicting clean trend and seasonal components.
        seq_len: Feature dimensionality (`feat_size`) of the time series.
        in_channels: Temporal sequence length (`seq_len`) of the time series.
        alphas_cumprod: Cumulative product $\\bar{\\alpha}_t$ of signal retention factors.
        alphas_cumprod_minus_1_sqrt: Precomputed $\\sqrt{1 - \\bar{\\alpha}_t}$.
        timesteps: Total number of diffusion steps $T$.
        posterior_var: Forward process posterior variance $\\tilde{\\beta}_t$.
        loss_weight: SNR-based per-timestep loss weighting vector.
        posterior_mean_coef1: Posterior mean coefficient for predicted $\\hat{x}_0$.
        posterior_mean_coef2: Posterior mean coefficient for current noisy state $x_t$.
        inference: Flag controlling whether `__call__` performs single-step denoising (`False`)
            or full reverse-diffusion sampling (`True`).
    """

    model: Transformer
    seq_len: int = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    alphas_cumprod: Array
    alphas_cumprod_minus_1_sqrt: Array
    timesteps: int = eqx.field(static=True)
    posterior_var: Array
    loss_weight: Array
    posterior_mean_coef1: Array
    inference: bool
    # sqrt_r_alphas_cumprod: Array = eqx.field(static=True)
    # sqrt_r1_alphas_cumprod: Array = eqx.field(static=True)
    posterior_mean_coef2: Array

    def __init__(
        self,
        seq_len: int,
        feat_size: int,
        n_layer_enc: int = 3,
        n_layer_dec: int = 6,
        timesteps: int = 1000,
        d_model: int = 1024,
        n_heads: int = 4,
        attn_p: float = 0.1,
        resid_p: float = 0.1,
        mlp_times: int = 4,
        conv_params: list | None = None,
        *,
        key: PRNGKeyArray,
        **kwargs,
    ) -> None:
        """Initializes the DiffusionTS model and precomputes cosine diffusion schedule buffers.

        Args:
            seq_len: Temporal length of input/generated time series.
            feat_size: Number of features/channels per time step.
            n_layer_enc: Number of Transformer encoder layers.
            n_layer_dec: Number of Transformer decoder layers.
            timesteps: Total number of diffusion steps $T$.
            d_model: Transformer hidden embedding dimension.
            n_heads: Number of attention heads.
            attn_p: Attention dropout probability.
            resid_p: Residual dropout probability.
            mlp_times: MLP hidden expansion factor.
            conv_params: Optional `[kernel_size, padding]` for seasonal output convolution.
            key: JAX PRNG key for initializing the Transformer backbone.
            **kwargs: Additional keyword arguments forwarded to `Transformer`.
        """
        self.seq_len = feat_size
        self.in_channels = seq_len
        self.model = Transformer(
            n_feat=feat_size,
            n_channel=seq_len,
            n_layer_enc=n_layer_enc,
            n_layer_dec=n_layer_dec,
            n_embd=d_model,
            n_heads=n_heads,
            attn_p=attn_p,
            resid_p=resid_p,
            mlp_times=mlp_times,
            max_len=seq_len,
            conv_params=conv_params,
            key=key,
            **kwargs,
        )

        betas = cosine_beta(timesteps)

        alphas = 1.0 - betas
        self.alphas_cumprod = jnp.cumprod(alphas, axis=0)
        self.alphas_cumprod_minus_1_sqrt = jnp.sqrt(1.0 - self.alphas_cumprod)

        cumprod_prev = jnp.pad(self.alphas_cumprod[:-1], (1, 0), constant_values=1.0)

        self.posterior_var = betas * (1 - cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef1 = (
            betas * jnp.sqrt(cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - cumprod_prev) * jnp.sqrt(alphas) / (1.0 - self.alphas_cumprod)
        )

        self.timesteps = timesteps
        self.loss_weight = (
            jnp.sqrt(alphas) * jnp.sqrt(1.0 - self.alphas_cumprod) / betas / 100
        )
        self.inference = False

    def extract(self, a: Array, t: Array, shape) -> Array:
        """Gathers schedule coefficients at indices `t` and reshapes for broadcasting.

        Args:
            a: 1D schedule array of length `timesteps`.
            t: Integer timestep array of shape `(batch_size,)`.
            shape: Target tensor shape used to determine trailing singleton dimensions.

        Returns:
            Broadcastable coefficient array of shape `(batch_size, 1, ...)`.
        """
        n = t.shape[0]
        out = jnp.take_along_axis(jax.lax.stop_gradient(a), t, axis=-1)
        return jnp.reshape(out, (n, *((1,) * (len(shape) - 1))))

    def q_sample(self, key: PRNGKeyArray, x: Array) -> tuple[Array, Array]:
        """Samples random timesteps $t \\sim \\mathcal{U}\\{0, \\dots, T-1\\}$ and applies forward diffusion $q(x_t | x_0)$.

        Args:
            key: JAX PRNG key for timestep and Gaussian noise sampling.
            x: Batch of clean time series of shape `(batch_size, seq_len, feat_size)`.

        Returns:
            A 2-tuple `(x_t, t)` containing the noisy batch `x_t` of shape
            `(batch_size, seq_len, feat_size)` and sampled integer timesteps `t` of shape `(batch_size,)`.
        """
        n = x.shape[0]
        k1, k2 = jax.random.split(key)
        t = jax.random.randint(k1, (n,), 0, self.timesteps)
        noise = jax.random.normal(k2, x.shape)
        return (
            self.extract(jnp.sqrt(self.alphas_cumprod), t, x.shape) * x
            + self.extract(self.alphas_cumprod_minus_1_sqrt, t, x.shape) * noise
        ), t  # .astype(jnp.float32)

    def noise(self, key: PRNGKeyArray, n: int) -> Array:
        """Samples a batch of standard Gaussian prior noise $x_T \\sim \\mathcal{N}(0, I)$.

        Args:
            key: JAX PRNG key for random sampling.
            n: Batch size (number of sequences to sample).

        Returns:
            Gaussian noise array of shape `(n, seq_len, feat_size)`.
        """
        return jax.random.normal(key, (n, self.in_channels, self.seq_len))

    @eqx.filter_jit
    def generate(self, x: Array, key: PRNGKeyArray, t: Array) -> Array:
        """Runs the reverse DDPM Markov chain from $t = T - 1$ down to $0$ via `jax.lax.scan`.

        Args:
            x: Initial Gaussian noise sequence of shape `(seq_len, feat_size)`.
            key: JAX PRNG key folded across reverse diffusion steps.
            t: Descending array of diffusion timesteps of shape `(timesteps, 1)`.

        Returns:
            Synthesized clean time series of shape `(seq_len, feat_size)`.
        """
        def f(carry, t):
            x, key, iter = carry
            key = jax.random.fold_in(key, iter)

            trend, season = self.model(x, t, key=key)  # ty: ignore[invalid-assignment]

            x_start = jnp.clip(trend + season, -1.0, 1.0)

            posterior_mean = (
                self.extract(self.posterior_mean_coef1, t, x.shape) * x_start
                + self.extract(self.posterior_mean_coef2, t, x.shape) * x
            )
            # posterior_var = self.model.extract(self.model.posterior_var, t, x.shape)
            clip_var = self.extract(
                jnp.log(jnp.clip(self.posterior_var, min=1e-20)), t, x.shape
            )

            noise = jax.lax.cond(
                jnp.all(t == 0),
                lambda k: jnp.zeros_like(x),
                lambda k: jax.random.normal(k, x.shape, dtype=jnp.float32),
                key,
            )

            pred = posterior_mean + jnp.exp(0.5 * clip_var) * noise

            return (pred, key, iter + 1), None

        (pred, _, _), _ = jax.lax.scan(f, (x, key, 0), t)

        return pred

    def __call__(
        self,
        x: Array,
        t: Array | None = None,
        return_res: bool = False,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Array, Array] | tuple[Array, Array, Array] | Array:
        """Performs single-step denoising (training) or full reverse diffusion generation (inference).

        Args:
            x: Noisy input sequence (training) or initial Gaussian noise (inference) of shape
                `(seq_len, feat_size)`.
            t: Diffusion timestep array (required when `inference=False`).
            return_res: Whether to return decomposed residual components separately during training.
            key: JAX PRNG key for stochastic layers or reverse sampling noise.

        Returns:
            During training (`not self.inference and t is not None`), returns predicted
            `(trend, season)` or `(trend, season_error, residual)` from `Transformer`.
            During inference, returns a generated time series of shape `(seq_len, feat_size)`.
        """
        if not self.inference and t is not None:
            return self.model(x, t, return_res, key=key)
        else:
            ts = jnp.expand_dims(jnp.arange(self.timesteps - 1, -1, step=-1), 1)
            x = self.generate(x, key, ts)
            return x


def cosine_beta(timesteps: int, s: float = 0.008) -> Array:
    """Computes the cosine variance schedule $\\beta_t$ proposed by Nichol & Dhariwal (2021).

    Args:
        timesteps: Total number of diffusion steps $T$.
        s: Small offset preventing $\\beta_t$ from becoming too small near $t = 0$.

    Returns:
        1D array of noise variances $\\beta_t \\in [0, 0.999]$ of shape `(timesteps,)`.
    """
    steps = timesteps + 1
    x = jnp.linspace(0, timesteps, steps, dtype=jnp.float32)
    alphas_cumprod = jnp.cos(((x / timesteps) + s) / (1 + s) * jnp.pi * 0.5) ** 2
    alphas_cumprod /= alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return jnp.clip(betas, 0, 0.999)

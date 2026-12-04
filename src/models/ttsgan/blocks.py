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
from einops import rearrange
from equinox import nn
from jaxtyping import Array, PRNGKeyArray


class MultiHeadedAttn(eqx.Module):
    """
    Multi-head scaled dot-product self-attention module.

    Attributes:
        emb_size: Total embedding dimension of the input and output sequences.
        num_heads: Number of parallel attention heads.
        keys: Linear projection layer for keys.
        queries: Linear projection layer for queries.
        values: Linear projection layer for values.
        attn_drop: Dropout layer applied to attention weights.
        projection: Output linear projection layer.
        inference: Flag controlling whether dropout is active.
    """

    emb_size: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    keys: nn.Linear
    queries: nn.Linear
    values: nn.Linear
    attn_drop: nn.Dropout
    projection: nn.Linear
    inference: bool

    def __init__(
        self, emb_size: int, num_heads: int, dropout: float, *, key: PRNGKeyArray
    ) -> None:
        """
        Initializes the MultiHeadedAttn module.

        Args:
            emb_size: Total embedding dimension. Must be divisible by `num_heads`.
            num_heads: Number of attention heads.
            dropout: Dropout probability applied to the attention matrix.
            key: JAX PRNG key for initializing linear layers.
        """
        self.inference = False
        self.emb_size = emb_size
        self.num_heads = num_heads

        keys = jax.random.split(key, 4)
        self.keys = nn.Linear(emb_size, emb_size, key=keys[0])
        self.queries = nn.Linear(emb_size, emb_size, key=keys[1])
        self.values = nn.Linear(emb_size, emb_size, key=keys[2])
        self.projection = nn.Linear(emb_size, emb_size, key=keys[3])
        self.attn_drop = nn.Dropout(dropout)

    def __call__(
        self, x: Array, mask: Array | None = None, *, key: PRNGKeyArray
    ) -> Array:
        """
        Applies multi-head self-attention to the input sequence.

        Args:
            x: Input sequence array of shape `(seq_len, emb_size)`.
            mask: Optional attention mask (currently unused in forward pass).
            key: JAX PRNG key for attention dropout.

        Returns:
            Output sequence array of shape `(seq_len, emb_size)`.
        """
        queries = rearrange(
            jax.vmap(self.queries, (0))(x), "n (h d) -> h n d", h=self.num_heads
        )
        keys = rearrange(
            jax.vmap(self.keys, (0))(x), "n (h d) -> h n d", h=self.num_heads
        )
        values = rearrange(
            jax.vmap(self.values, (0))(x), "n (h d) -> h n d", h=self.num_heads
        )
        energy = jnp.einsum("hqd, hkd -> hqk", queries, keys)

        scaling = jnp.sqrt(self.emb_size)

        attn = jax.nn.softmax(energy / scaling, axis=-1)

        attn = self.attn_drop(attn, key=key, inference=self.inference)

        out = rearrange(jnp.einsum("hal, hlv -> hav", attn, values), "h n d -> n (h d)")

        return jax.vmap(self.projection, in_axes=(0))(out)


class AttnBlock(eqx.Module):
    """
    Pre-norm multi-head self-attention block with output dropout.

    Attributes:
        norm: Layer normalization applied prior to self-attention.
        dropout: Dropout layer applied to the attention output.
        attn: Multi-head self-attention layer.
        inference: Flag controlling whether dropout is active.
    """

    norm: nn.LayerNorm
    dropout: nn.Dropout
    attn: MultiHeadedAttn
    inference: bool

    def __init__(
        self,
        emb_size: int,
        num_heads: int = 5,
        dropout: float = 0.5,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initializes the AttnBlock module.

        Args:
            emb_size: Embedding dimension of the input sequence.
            num_heads: Number of attention heads.
            dropout: Dropout probability for attention weights and block output.
            key: JAX PRNG key for initializing sub-layers.
        """
        self.inference = False
        self.norm = nn.LayerNorm(emb_size)
        self.attn = MultiHeadedAttn(emb_size, num_heads, dropout, key=key)
        self.dropout = nn.Dropout(dropout)

    def __call__(self, x: Array, *, key: PRNGKeyArray, mask: Array | None) -> Array:
        """
        Forward pass through layer normalization, self-attention, and dropout.

        Args:
            x: Input sequence array of shape `(seq_len, emb_size)`.
            key: JAX PRNG key split between attention and output dropout.
            mask: Optional attention mask passed to `MultiHeadedAttn`.

        Returns:
            Output sequence array of shape `(seq_len, emb_size)`.
        """
        k1, k2 = jax.random.split(key, 2)
        x = jax.vmap(self.norm)(x)
        x = self.attn(x, mask, key=k1)
        return self.dropout(x, key=k2)


class FeedForwardBlock(eqx.Module):
    """
    Pre-norm position-wise feed-forward network (MLP) block with GELU activation.

    Attributes:
        norm: Layer normalization applied prior to the first linear projection.
        dropout1: Dropout layer applied after the GELU activation.
        dropout2: Dropout layer applied after the second linear projection.
        fc1: Expansion linear layer (`emb_size -> emb_size * expansion`).
        fc2: Contraction linear layer (`emb_size * expansion -> emb_size`).
        inference: Flag controlling whether dropout is active.
    """

    norm: nn.LayerNorm
    dropout1: nn.Dropout
    dropout2: nn.Dropout
    fc1: nn.Linear
    fc2: nn.Linear
    inference: bool

    def __init__(
        self, emb_size: int, expansion: int, drop_p: float, *, key: PRNGKeyArray
    ) -> None:
        """
        Initializes the FeedForwardBlock module.

        Args:
            emb_size: Input and output embedding dimension.
            expansion: Multiplier determining the hidden layer width.
            drop_p: Dropout probability applied after both linear transformations.
            key: JAX PRNG key for initializing linear layers.
        """
        k1, k2 = jax.random.split(key, 2)
        self.inference = False
        self.norm = nn.LayerNorm(emb_size)
        self.dropout1 = nn.Dropout(drop_p)
        self.dropout2 = nn.Dropout(drop_p)
        self.fc1 = nn.Linear(emb_size, emb_size * expansion, key=k1)
        self.fc2 = nn.Linear(emb_size * expansion, emb_size, key=k2)

    def __call__(
        self, x: Array, *, key: PRNGKeyArray, mask: Array | None = None
    ) -> Array:
        """
        Applies position-wise feed-forward transformation to the sequence.

        Args:
            x: Input sequence array of shape `(seq_len, emb_size)`.
            key: JAX PRNG key split between the two dropout layers.
            mask: Optional mask argument kept for interface compatibility (unused).

        Returns:
            Output sequence array of shape `(seq_len, emb_size)`.
        """
        k1, k2 = jax.random.split(key)
        x = jax.vmap(self.norm)(x)

        x = jax.nn.gelu(jax.vmap(self.fc1)(x), approximate=False)
        x = self.dropout1(x, key=k1, inference=self.inference)
        x = jax.vmap(self.fc2)(x)

        return self.dropout2(x, key=k2, inference=self.inference)


class ResidualAdd(eqx.Module):
    """
    Wrapper module that adds a residual skip connection around a sub-layer.

    Attributes:
        fn: Wrapped sub-layer (`AttnBlock` or `FeedForwardBlock`).
        inference: Flag controlling inference mode behavior.
    """

    fn: AttnBlock | FeedForwardBlock
    inference: bool

    def __init__(self, fn: AttnBlock | FeedForwardBlock) -> None:
        """
        Initializes the ResidualAdd wrapper.

        Args:
            fn: The sub-layer module to wrap with a skip connection.
        """
        self.fn = fn
        self.inference = False

    def __call__(
        self, x: Array, *, key: PRNGKeyArray, mask: Array | None = None
    ) -> Array:
        """
        Computes `x + fn(x)`.

        Args:
            x: Input array of shape `(seq_len, emb_size)`.
            key: JAX PRNG key forwarded to the wrapped sub-layer.
            mask: Optional mask forwarded to the wrapped sub-layer.

        Returns:
            Sum of the input and sub-layer output, of shape `(seq_len, emb_size)`.
        """
        res = x
        x = self.fn(x, key=key, mask=mask)
        return x + res

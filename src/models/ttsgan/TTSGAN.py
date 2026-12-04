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
from einops import rearrange, reduce
from equinox import nn
from jaxtyping import Array, PRNGKeyArray

from .blocks import *


class EncoderBlock(eqx.Module):
    """
    Single Transformer encoder layer combining residual attention and MLP blocks.

    Attributes:
        attn: Multi-head self-attention block wrapped in a residual connection.
        ff: Position-wise feed-forward block wrapped in a residual connection.
        inference: Flag controlling inference mode behavior.
    """

    attn: ResidualAdd
    ff: ResidualAdd
    inference: bool

    def __init__(
        self,
        emb_size: int,
        num_heads: int = 5,
        drop_p: float = 0.5,
        forward_expansion: int = 4,
        forward_drop: float = 0.5,
        *,
        key: PRNGKeyArray,
        **kwargs,
    ) -> None:
        """
        Initializes an EncoderBlock.

        Args:
            emb_size: Embedding dimension of sequence tokens.
            num_heads: Number of self-attention heads.
            drop_p: Dropout probability within the attention block.
            forward_expansion: Hidden dimension expansion factor for the MLP block.
            forward_drop: Dropout probability within the MLP block.
            key: JAX PRNG key for initializing sub-blocks.
            **kwargs: Additional ignored keyword arguments.
        """
        self.inference = False
        k1, k2 = jax.random.split(key)
        self.attn = ResidualAdd(AttnBlock(emb_size, num_heads, drop_p, key=k1))
        self.ff = ResidualAdd(
            FeedForwardBlock(emb_size, forward_expansion, forward_drop, key=k2)
        )

    def __call__(
        self, x: Array, *, key: PRNGKeyArray, mask: Array | None = None
    ) -> Array:
        """
        Passes input tokens sequentially through attention and feed-forward blocks.

        Args:
            x: Input sequence array of shape `(seq_len, emb_size)`.
            key: JAX PRNG key split between attention and feed-forward layers.
            mask: Optional attention mask.

        Returns:
            Transformed sequence array of shape `(seq_len, emb_size)`.
        """
        k1, k2 = jax.random.split(key)
        x = self.attn(x, key=k1, mask=mask)
        return self.ff(x, key=k2, mask=None)


class Encoder(eqx.Module):
    """
    Stack of Transformer encoder blocks.

    Attributes:
        block: List of sequential `EncoderBlock` layers.
        inference: Flag controlling inference mode behavior.
    """

    block: list[EncoderBlock]
    inference: bool

    def __init__(self, depth=8, *, key: PRNGKeyArray, **kwargs) -> None:
        """
        Initializes a stack of `depth` Transformer encoder blocks.

        Args:
            depth: Number of stacked `EncoderBlock` layers.
            key: JAX PRNG key split across each layer.
            **kwargs: Keyword arguments forwarded to `EncoderBlock.__init__`.
        """
        self.inference = False
        keys = jax.random.split(key, depth)
        self.block = [EncoderBlock(key=keys[i], **kwargs) for i in range(depth)]

    def __call__(
        self,
        x: Array,
        *,
        key: PRNGKeyArray,
        mask: Array | None = None,
    ) -> Array:
        """
        Passes input sequence through all stacked encoder layers.

        Args:
            x: Input sequence array of shape `(seq_len, emb_size)`.
            key: JAX PRNG key folded per layer index for deterministic stochasticity.
            mask: Optional attention mask forwarded to each layer.

        Returns:
            Encoded sequence array of shape `(seq_len, emb_size)`.
        """
        for i, layer in enumerate(self.block):
            key = jax.random.fold_in(key, i)
            x = layer(x, key=key, mask=mask)
        return x


class PatchEmbedding(eqx.Module):
    """
    Splits a 1D multivariate time series into patches, projects them, and adds positional embeddings.

    Based on the Vision Transformer (ViT) / TTS-GAN patch tokenization scheme, prepending
    a learnable classification (`[CLS]`) token to the sequence of flattened time patches.

    Attributes:
        projection: Linear layer mapping flattened patches to `emb_size`.
        cls_tokens: Learnable `[CLS]` token embedding of shape `(1, emb_size)`.
        positions: Learnable positional embeddings of shape `(num_patches + 1, emb_size)`.
        patch_size: Temporal length of each non-overlapping patch.
    """

    projection: nn.Linear
    cls_tokens: Array
    positions: Array
    patch_size: int = eqx.field(static=True)

    def __init__(
        self,
        seq_length: int,
        in_channels: int = 21,
        patch_size: int = 16,
        emb_size: int = 100,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initializes the PatchEmbedding module.

        Args:
            seq_length: Total temporal length of the input time series. Must be divisible by `patch_size`.
            in_channels: Number of features/channels at each time step.
            patch_size: Number of time steps grouped into a single patch.
            emb_size: Output token embedding dimension.
            key: JAX PRNG key for initializing projection weights, `[CLS]`, and positional embeddings.
        """
        k1, k2, k3 = jax.random.split(key, 3)
        self.projection = nn.Linear(patch_size * in_channels, emb_size, key=k1)
        self.patch_size = patch_size

        self.cls_tokens = jax.random.normal(k2, shape=(1, emb_size))
        self.positions = jax.random.normal(
            k3, shape=((seq_length // patch_size) + 1, emb_size)
        )

    def __call__(self, x: Array) -> Array:
        """
        Tokenizes a multivariate time series into embedded patch tokens.

        Args:
            x: Input time series array of shape `(seq_length, in_channels)`.

        Returns:
            Embedded token sequence of shape `((seq_length // patch_size) + 1, emb_size)`.
        """
        x = rearrange(x, "... (w s) c -> ... w (s c)", s=self.patch_size)
        x = jax.vmap(self.projection, in_axes=(0))(x)
        x = jnp.concatenate([self.cls_tokens, x], axis=0)
        return x + self.positions


class ClassificationHead(eqx.Module):
    """
    Discriminator classification head using global mean pooling over sequence tokens.

    Attributes:
        norm: Layer normalization applied after token mean pooling.
        fc: Final linear projection producing class/validity logits.
    """

    norm: nn.LayerNorm
    fc: nn.Linear

    def __init__(self, emb_size: int = 100, n_classes=2, *, key: PRNGKeyArray) -> None:
        """
        Initializes the ClassificationHead module.

        Args:
            emb_size: Input token embedding dimension.
            n_classes: Number of output logits (e.g., `1` for binary real/fake discrimination).
            key: JAX PRNG key for initializing the final linear layer.
        """
        self.norm = nn.LayerNorm(emb_size)
        self.fc = nn.Linear(emb_size, n_classes, key=key)

    def __call__(self, x: Array) -> Array:
        """
        Pools token embeddings and projects to output logits.

        Args:
            x: Sequence embedding array of shape `(num_tokens, emb_size)`.

        Returns:
            Logits array of shape `(n_classes,)`.
        """
        x = reduce(x, "n e -> e", reduction="mean")
        x = self.norm(x)
        return self.fc(x)


class Generator(eqx.Module):
    """
    Transformer-based time series generator from the TTS-GAN architecture.

    Maps a 1D latent noise vector into a synthetic multivariate time series by projecting
    to a sequence of embeddings, adding positional encodings, passing through Transformer
    encoder blocks, and applying a 1x1 2D convolution to project to output channels.

    Attributes:
        inference: Flag controlling inference mode behavior.
        seq_len: Target temporal length of generated sequences.
        patch_size: Patch size hyperparameter stored for configuration reference.
        embeded_dim: Internal Transformer embedding dimension.
        latent_dim: Dimension of the input latent noise vector.
        channels: Number of output time-series features/channels.
        l1: Initial linear projection mapping `latent_dim` to `seq_len * embeded_dim`.
        pos_emb: Learnable positional embedding array of shape `(seq_len, embeded_dim)`.
        block1: Transformer `Encoder` stack processing the temporal embeddings.
        deconv: 1x1 `Conv2d` layer mapping `embeded_dim` to `channels`.
    """

    inference: bool
    seq_len: int = eqx.field(static=True)
    patch_size: int = eqx.field(static=True)
    embeded_dim: int = eqx.field(static=True)
    latent_dim: int = eqx.field(static=True)
    channels: int = eqx.field(static=True)
    l1: nn.Linear
    pos_emb: Array
    block1: Encoder
    deconv: nn.Conv2d

    def __init__(
        self,
        seq_len: int,
        patch_size: int = 15,
        channels: int = 3,
        latent_dim: int = 100,
        embeded_dim: int = 100,
        depth: int = 3,
        num_heads: int = 5,
        forward_drop: float = 0.5,
        attn_drop: float = 0.5,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initializes the TTS-GAN Generator.

        Args:
            seq_len: Length of the generated time series.
            patch_size: Patch size parameter (kept for interface symmetry with Discriminator).
            channels: Number of output channels/variables in the generated time series.
            latent_dim: Dimensionality of the Gaussian latent input vector.
            embeded_dim: Hidden embedding dimension of the Transformer encoder.
            depth: Number of Transformer encoder layers.
            num_heads: Number of attention heads in each encoder layer.
            forward_drop: Dropout rate in feed-forward blocks.
            attn_drop: Dropout rate in attention blocks.
            key: JAX PRNG key for parameter initialization.
        """
        k1, k2, k3 = jax.random.split(key, 3)
        self.inference = False
        self.seq_len = seq_len
        self.patch_size = patch_size
        self.embeded_dim = embeded_dim
        self.latent_dim = latent_dim
        self.channels = channels
        self.l1 = nn.Linear(latent_dim, seq_len * embeded_dim, key=k1)
        self.pos_emb = jnp.zeros((seq_len, embeded_dim), jnp.float32)
        self.block1 = Encoder(
            depth=depth,
            emb_size=embeded_dim,
            drop_p=attn_drop,
            forward_drop=forward_drop,
            num_heads=num_heads,
            key=k2,
        )

        self.deconv = nn.Conv2d(embeded_dim, channels, 1, 1, 0, key=k3)

    def noise(self, key: PRNGKeyArray, n: int) -> Array:
        """
        Samples a batch of standard normal latent vectors.

        Args:
            key: JAX PRNG key for random sampling.
            n: Batch size (number of latent vectors to sample).

        Returns:
            Gaussian noise array of shape `(n, latent_dim)`.
        """
        return jax.random.normal(key, (n, self.latent_dim))

    def __call__(self, x: Array, *, key: PRNGKeyArray) -> Array:
        """
        Synthesizes a single multivariate time series from a latent noise vector.

        Args:
            x: Latent noise vector of shape `(latent_dim,)`.
            key: JAX PRNG key for dropout within the Transformer encoder.

        Returns:
            Generated time series array of shape `(seq_len, channels)`.
        """
        x = self.l1(x).reshape(self.seq_len, self.embeded_dim)

        x = x + self.pos_emb

        x = self.block1(x, key=key)

        out = self.deconv(x.T[:, None, :])

        return out[:, 0, :].T


class Discriminator(eqx.Module):
    """
    Vision-Transformer-style time series discriminator from the TTS-GAN architecture.

    Splits input time series into non-overlapping temporal patches, embeds them with
    positional encodings, processes them with a Transformer encoder, and predicts
    real/fake validity logits.

    Attributes:
        patch: `PatchEmbedding` layer converting raw sequences into patch tokens.
        encoder: Transformer `Encoder` stack.
        head: `ClassificationHead` mapping pooled embeddings to discrimination logits.
    """

    patch: PatchEmbedding
    encoder: Encoder
    head: ClassificationHead

    def __init__(
        self,
        seq_length: int,
        in_channels: int = 3,
        patch_size: int = 15,
        emb_size: int = 50,
        depth: int = 3,
        n_classes: int = 1,
        *,
        key: PRNGKeyArray,
        **kwargs,
    ) -> None:
        """
        Initializes the TTS-GAN Discriminator.

        Args:
            seq_length: Temporal length of input time series.
            in_channels: Number of channels/features in the input time series.
            patch_size: Number of time steps per patch token.
            emb_size: Hidden embedding dimension of the Transformer encoder.
            depth: Number of Transformer encoder layers.
            n_classes: Output logit dimensionality (`1` for standard GAN critic).
            key: JAX PRNG key for parameter initialization.
            **kwargs: Additional keyword arguments forwarded to `Encoder` (e.g., `attn_drop`, `num_heads`).
        """
        k1, k2, k3 = jax.random.split(key, 3)
        self.patch = PatchEmbedding(
            seq_length, in_channels, patch_size, emb_size, key=k1
        )
        self.encoder = Encoder(
            depth,
            emb_size=emb_size,
            drop_p=kwargs.pop("attn_drop", 0.5),
            key=k2,
            **kwargs,
        )

        self.head = ClassificationHead(emb_size, n_classes, key=k3)

    def __call__(self, x: Array, *, key: PRNGKeyArray) -> Array:
        """
        Evaluates a single time series sample and outputs a validity score.

        Args:
            x: Input time series array of shape `(seq_length, in_channels)`.
            key: JAX PRNG key for dropout within the Transformer encoder.

        Returns:
            Discriminator logit array of shape `(n_classes,)`.
        """
        x = self.patch(x)

        x = self.encoder(x, key=key)

        return self.head(x)

import equinox as eqx
import jax
import jax.numpy as jnp
from einops import rearrange, reduce, repeat
from equinox import nn
from jaxtyping import Array, PRNGKeyArray

from .blocks import *


class EncoderBlock(eqx.Module):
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
    ):
        self.inference = False
        k1, k2 = jax.random.split(key)
        self.attn = ResidualAdd(AttnBlock(emb_size, num_heads, drop_p, key=k1))
        self.ff = ResidualAdd(
            FeedForwardBlock(emb_size, forward_expansion, forward_drop, key=k2)
        )

    def __call__(self, x: Array, *, key: PRNGKeyArray, mask: Array | None = None):
        k1, k2 = jax.random.split(key)
        x = self.attn(x, key=k1, mask=mask)
        return self.ff(x, key=k2, mask=None)


class Encoder(eqx.Module):
    block: list[EncoderBlock]
    inference: bool

    def __init__(self, depth=8, *, key: PRNGKeyArray, **kwargs):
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
        for i, layer in enumerate(self.block):
            key = jax.random.fold_in(key, i)
            x = layer(x, key=key, mask=mask)
        return x


class PatchEmbedding(eqx.Module):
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
    ):
        k1, k2, k3 = jax.random.split(key, 3)
        self.projection = nn.Linear(patch_size * in_channels, emb_size, key=k1)
        self.patch_size = patch_size

        self.cls_tokens = jax.random.normal(k2, shape=(1, emb_size))
        self.positions = jax.random.normal(
            k3, shape=((seq_length // patch_size) + 1, emb_size)
        )

    def __call__(self, x: Array) -> Array:
        x = rearrange(x, "... (w s) c -> ... w (s c)", s=self.patch_size)
        x = jax.vmap(self.projection, in_axes=(0))(x)
        x = jnp.concatenate([self.cls_tokens, x], axis=0)
        return x + self.positions


class ClassificationHead(eqx.Module):
    norm: nn.LayerNorm
    fc: nn.Linear

    def __init__(self, emb_size: int = 100, n_classes=2, *, key: PRNGKeyArray):
        self.norm = nn.LayerNorm(emb_size)
        self.fc = nn.Linear(emb_size, n_classes, key=key)

    def __call__(self, x: Array) -> Array:
        x = reduce(x, "n e -> e", reduction="mean")
        x = self.norm(x)
        return self.fc(x)


class Generator(eqx.Module):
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
    ):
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

    def noise(self, key: PRNGKeyArray, n: int):
        return jax.random.normal(key, (n, self.latent_dim))

    def __call__(self, x: Array, *, key: PRNGKeyArray):
        x = self.l1(x).reshape(self.seq_len, self.embeded_dim)

        x = x + self.pos_emb

        x = self.block1(x, key=key)

        # x = x.reshape(1, x.shape[0], x.shape[1])

        out = self.deconv(x.T[:, None, :])

        return out[:, 0, :].T


class Discriminator(eqx.Module):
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
    ):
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
        x = self.patch(x)

        x = self.encoder(x, key=key)

        return self.head(x)

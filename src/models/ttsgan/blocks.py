import equinox as eqx
import jax
import jax.numpy as jnp
from einops import rearrange, reduce, repeat
from equinox import nn
from jaxtyping import Array, PRNGKeyArray


class MultiHeadedAttn(eqx.Module):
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
    ):
        self.inference = False
        self.emb_size = emb_size
        self.num_heads = num_heads

        keys = jax.random.split(key, 4)
        self.keys = nn.Linear(emb_size, emb_size, key=keys[0])
        self.queries = nn.Linear(emb_size, emb_size, key=keys[1])
        self.values = nn.Linear(emb_size, emb_size, key=keys[2])
        self.projection = nn.Linear(emb_size, emb_size, key=keys[3])
        self.attn_drop = nn.Dropout(dropout)

    def __call__(self, x: Array, mask: Array | None = None, *, key: PRNGKeyArray):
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

        # fill_value = jnp.finfo(jnp.float32).min
        # energy = jnp.where(~mask, energy, fill_value)

        scaling = jnp.sqrt(self.emb_size)

        attn = jax.nn.softmax(energy / scaling, axis=-1)

        attn = self.attn_drop(attn, key=key, inference=self.inference)

        out = rearrange(jnp.einsum("hal, hlv -> hav", attn, values), "h n d -> n (h d)")

        return jax.vmap(self.projection, in_axes=(0))(out)


class AttnBlock(eqx.Module):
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
    ):
        self.inference = False
        self.norm = nn.LayerNorm(emb_size)
        self.attn = MultiHeadedAttn(emb_size, num_heads, dropout, key=key)
        self.dropout = nn.Dropout(dropout)

    def __call__(self, x: Array, *, key: PRNGKeyArray, mask: Array | None):
        k1, k2 = jax.random.split(key, 2)
        x = jax.vmap(self.norm)(x)
        x = self.attn(x, mask, key=k1)
        return self.dropout(x, key=k2)


class FeedForwardBlock(eqx.Module):
    norm: nn.LayerNorm
    dropout1: nn.Dropout
    dropout2: nn.Dropout
    fc1: nn.Linear
    fc2: nn.Linear
    inference: bool

    def __init__(
        self, emb_size: int, expansion: int, drop_p: float, *, key: PRNGKeyArray
    ):
        k1, k2 = jax.random.split(key, 2)
        self.inference = False
        self.norm = nn.LayerNorm(emb_size)
        self.dropout1 = nn.Dropout(drop_p)
        self.dropout2 = nn.Dropout(drop_p)
        self.fc1 = nn.Linear(emb_size, emb_size * expansion, key=k1)
        self.fc2 = nn.Linear(emb_size * expansion, emb_size, key=k2)

    def __call__(self, x: Array, *, key: PRNGKeyArray, mask: Array | None = None):
        k1, k2 = jax.random.split(key)
        x = jax.vmap(self.norm)(x)

        x = jax.nn.gelu(jax.vmap(self.fc1)(x), approximate=False)
        x = self.dropout1(x, key=k1, inference=self.inference)
        x = jax.vmap(self.fc2)(x)

        return self.dropout2(x, key=k2, inference=self.inference)


class ResidualAdd(eqx.Module):
    fn: AttnBlock | FeedForwardBlock
    inference: bool

    def __init__(self, fn: AttnBlock | FeedForwardBlock):
        self.fn = fn
        self.inference = False

    def __call__(self, x: Array, *, key: PRNGKeyArray, mask: Array | None = None):
        res = x
        x = self.fn(x, key=key, mask=mask)
        return x + res

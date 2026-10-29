import re

import jax
import jax.sharding as js
from equinox import Module, filter_shard, filter_vmap
from jaxtyping import Array, PRNGKeyArray


class Sharding:
    def __init__(self, axis: str = "batch"):
        n = len(jax.devices())
        self.mesh = jax.make_mesh((n,), (axis,), axis_types=(js.AxisType.Auto,))
        self.data = js.NamedSharding(self.mesh, js.PartitionSpec(axis))
        self.rep = js.NamedSharding(self.mesh, js.PartitionSpec())
        self.n = n

    def replicate(self, tree):
        return filter_shard(tree, self.rep)

    def batch(self, tree):
        return filter_shard(tree, self.data)


@jax.tree_util.Partial(filter_vmap, in_axes=(None, 0, None, None))
def _step(model: Module, key: PRNGKeyArray, seq_len: int, dim: int) -> Array:
    z = jax.random.uniform(key, shape=(seq_len, dim), minval=0, maxval=1)
    return model(z, key=key)


def generate(model: Module, data: Array, *, key: PRNGKeyArray) -> Array:
    steps, seq_len, dim = data.shape
    keys = jax.random.split(key, steps)
    syn_data = _step(model, keys, seq_len, dim)
    return syn_data

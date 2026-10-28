import jax
from equinox import Module, filter_vmap
from jaxtyping import Array, PRNGKeyArray


@jax.tree_util.Partial(filter_vmap, in_axes=(None, 0, None, None))
def _step(model: Module, key: PRNGKeyArray, seq_len: int, dim: int) -> Array:
    z = jax.random.uniform(key, shape=(seq_len, dim), minval=0, maxval=1)
    return model(z)


def generate(model: Module, data: Array, *, key: PRNGKeyArray) -> Array:
    steps, seq_len, dim = data.shape
    keys = jax.random.split(key, steps)
    syn_data = _step(model, keys, seq_len, dim)
    return syn_data

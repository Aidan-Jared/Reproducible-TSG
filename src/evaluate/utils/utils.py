from jax import jit
import jax.numpy as jnp


@jit
def _center(x):
    return x - x.mean((0, 1), keepdims=True)


@jit
def _skew(x):
    x = _center(x)
    x3 = jnp.pow(x, 3).mean((0, 1), keepdims=True)
    x3_std = jnp.pow(x.std((0, 1), keepdims=True), 3)
    return (x3 / x3_std)[0, 0]


@jit
def _kur(x):
    x = _center(x)
    x4 = jnp.pow(x, 4).mean((0, 1), keepdims=True)
    x4_std = jnp.pow(x.var((0, 1), keepdims=True), 2)
    return ((x4 / x4_std) - 3)[0, 0]

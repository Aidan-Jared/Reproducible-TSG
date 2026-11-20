# import equinox as eqx
from equinox import Module
from jax.random import uniform
from jaxtyping import Array, PRNGKeyArray

from src.utils import Dataset


class Random(Module):
    shape: tuple

    def __init__(self, data: Array):
        self.shape = data.shape

    def noise(self, key: PRNGKeyArray, n: int):
        return uniform(key, shape=(n, *(self.shape[-2:])))

    def __call__(self, x: Array, *, key: PRNGKeyArray):
        return x


def train_random(
    train_ds: Dataset,
    *,
    seed: int,
    key: PRNGKeyArray,
    **kwargs,
):

    return Random(train_ds._data)

# import equinox as eqx
from equinox import Module
from jaxtyping import Array, PRNGKeyArray

from src.utils import Dataset


class JustCopy(Module):
    data: Array

    def __init__(self, data: Array):
        self.data = data

    def noise(self, key: PRNGKeyArray, n: int):
        return self.data

    def __call__(self, x: Array, *, key: PRNGKeyArray):
        return x


def train_justcopy(
    train_ds: Dataset,
    *,
    seed: int,
    key: PRNGKeyArray,
    **kwargs,
):

    return JustCopy(train_ds._data)

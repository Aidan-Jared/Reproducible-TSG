"""Random uniform baseline generator for synthetic time-series evaluation."""

from equinox import Module
from jax.random import uniform
from jaxtyping import Array, PRNGKeyArray

from src.utils import Dataset


class Random(Module):
    """Baseline generative model that outputs uniform random noise in $[0, 1)$.

    Used as a lower-bound sanity check for synthetic time-series quality and fidelity
    metrics.

    Attributes:
        shape: Shape tuple `(num_samples, seq_len, feat_dim)` of the reference dataset.
    """

    shape: tuple

    def __init__(self, data: Array) -> None:
        """Initializes the Random baseline module.

        Args:
            data: Reference dataset array of shape `(num_samples, seq_len, feat_dim)`.
        """
        self.shape = data.shape

    def noise(self, key: PRNGKeyArray, n: int) -> Array:
        """Samples a batch of uniform random time series in $[0, 1)$.

        Args:
            key: JAX PRNG key for random sampling.
            n: Number of synthetic sequences to sample.

        Returns:
            Uniform random array of shape `(n, seq_len, feat_dim)`.
        """
        return uniform(key, shape=(n, *(self.shape[-2:])))

    def __call__(self, x: Array, *, key: PRNGKeyArray) -> Array:
        """Identity pass returning the sampled random noise sequence unchanged.

        Args:
            x: Input noise sequence of shape `(seq_len, feat_dim)`.
            key: JAX PRNG key (unused; kept for uniform generator interface).

        Returns:
            The input sequence `x` of shape `(seq_len, feat_dim)`.
        """
        return x


def train_random(
    train_ds: Dataset,
    *,
    seed: int,
    key: PRNGKeyArray,
    **kwargs,
) -> Random:
    """Instantiates a `Random` baseline generator matching the shape of `train_ds`.

    Args:
        train_ds: Training `Dataset` providing target sequence dimensions.
        seed: Random seed (unused; accepted for trainer signature compatibility).
        key: JAX PRNG key (unused; accepted for trainer signature compatibility).
        **kwargs: Additional ignored keyword arguments.

    Returns:
        An initialized `Random` module configured to the shape of `train_ds._data`.
    """
    return Random(train_ds._data)

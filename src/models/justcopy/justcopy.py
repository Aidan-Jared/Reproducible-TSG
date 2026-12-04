"""Training-data copy baseline model for memorization and privacy sanity checks."""

from equinox import Module
from jaxtyping import Array, PRNGKeyArray

from src.utils import Dataset


class JustCopy(Module):
    """Baseline generative model that directly returns verbatim training sequences.

    Used as an upper-bound fidelity / memorization benchmark to evaluate whether
    synthetic data metrics detect training set copying.

    Attributes:
        data: Stored training dataset array of shape `(num_samples, seq_len, feat_dim)`.
    """

    data: Array

    def __init__(self, data: Array) -> None:
        """Initializes the JustCopy baseline module.

        Args:
            data: Training dataset array of shape `(num_samples, seq_len, feat_dim)`.
        """
        self.data = data

    def noise(self, key: PRNGKeyArray, n: int) -> Array:
        """Returns the stored training dataset directly as candidate samples.

        Args:
            key: JAX PRNG key (unused).
            n: Requested sample count (unused; returns full `self.data`).

        Returns:
            Training data array of shape `(num_samples, seq_len, feat_dim)`.
        """
        return self.data

    def __call__(self, x: Array, *, key: PRNGKeyArray) -> Array:
        """Identity pass returning the training sequence unchanged.

        Args:
            x: Input training sequence of shape `(seq_len, feat_dim)`.
            key: JAX PRNG key (unused; kept for uniform generator interface).

        Returns:
            The input sequence `x` of shape `(seq_len, feat_dim)`.
        """
        return x


def train_justcopy(
    train_ds: Dataset,
    *,
    seed: int,
    key: PRNGKeyArray,
    **kwargs,
) -> JustCopy:
    """Instantiates a `JustCopy` baseline holding the training dataset.

    Args:
        train_ds: Training `Dataset` whose `_data` array will be memorized.
        seed: Random seed (unused; accepted for trainer signature compatibility).
        key: JAX PRNG key (unused; accepted for trainer signature compatibility).
        **kwargs: Additional ignored keyword arguments.

    Returns:
        An initialized `JustCopy` module storing `train_ds._data`.
    """
    return JustCopy(train_ds._data)

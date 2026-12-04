"""JAX/Equinox implementation of TimeGAN (Time-Series Generative Adversarial Networks).

Based on the paper:
    Jinsung Yoon, Daniel Jarrett, and Mihaela van der Schaar,
    "Time-series Generative Adversarial Networks,"
    in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 32, 2019.
    Link: https://papers.nips.cc/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html

Adapted from the official TensorFlow implementation:
    https://github.com/jsyoon0823/TimeGAN
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray


class RNNBlock(eqx.Module):
    """Multi-layer recurrent neural network block with a per-step linear output projection.

    Used as the shared architectural backbone for the TimeGAN Embedder, Recovery,
    Generator, Supervisor, and Discriminator sub-networks.

    Attributes:
        cells: Tuple of sequential `eqx.nn.GRUCell` or `eqx.nn.LSTMCell` layers.
        out: Time-distributed linear projection mapping final hidden states to `out_size`.
        cell_type: Recurrent cell variant (`"gru"` or `"lstm"`).
        hidden_size: Number of hidden units per recurrent layer.
        in_channels: Input feature dimensionality at each time step.
        activation: Whether to apply a `sigmoid` activation to the linear outputs.
    """

    cells: tuple
    out: eqx.nn.Linear
    cell_type: str = eqx.field(static=True)
    hidden_size: int = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    activation: bool = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        hidden_size: int,
        num_layers: int,
        out_size: int,
        cell_type: str = "gru",
        activation: bool = True,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Initializes the RNNBlock module.

        Args:
            in_channels: Number of input features per time step.
            hidden_size: Hidden state width for all stacked recurrent cells.
            num_layers: Number of stacked recurrent layers.
            out_size: Output feature dimensionality per time step.
            cell_type: Type of recurrent cell (`"gru"` or `"lstm"`).
            activation: If `True`, applies `jax.nn.sigmoid` to the output projection.
            key: JAX PRNG key for initializing recurrent cells and output projection.

        Raises:
            ValueError: If `cell_type` is not `"gru"` or `"lstm"`.
        """
        cells = {"gru": eqx.nn.GRUCell, "lstm": eqx.nn.LSTMCell}
        if cell_type not in cells:
            raise ValueError(
                f"cell_type must be one of {list(cells)}, got {cell_type!r}"
            )

        keys = jax.random.split(key, num_layers + 1)
        self.cells = tuple(
            cells[cell_type](
                in_channels if i == 0 else hidden_size, hidden_size, key=keys[i]
            )
            for i in range(num_layers)
        )
        self.out = eqx.nn.Linear(hidden_size, out_size, key=keys[-1])
        self.cell_type = cell_type
        self.hidden_size = hidden_size
        self.activation = activation
        self.in_channels = in_channels

    def _init_state(self) -> tuple[tuple[Array, Array] | Array, ...]:
        """Creates zero-initialized hidden (and cell) states for all recurrent layers.

        Returns:
            Tuple of zero arrays of shape `(hidden_size,)` for GRU, or tuples of
            `(hidden, cell)` zero arrays for LSTM.
        """
        h = jnp.zeros(self.hidden_size, dtype=jnp.float32)
        return tuple((h, h) if self.cell_type == "lstm" else h for _ in self.cells)

    def _hidden(self, state: Array) -> Array:
        """Extracts the hidden state vector from a cell's state representation.

        Args:
            state: Hidden array (GRU) or `(hidden, cell)` tuple (LSTM).

        Returns:
            Hidden state array of shape `(hidden_size,)`.
        """
        return state[0] if self.cell_type == "lstm" else state

    def __call__(self, x: Array) -> Array:
        """Unrolls the recurrent stack across a single time series sequence via `jax.lax.scan`.

        Args:
            x: Input sequence array of shape `(seq_len, in_channels)`.

        Returns:
            Output sequence array of shape `(seq_len, out_size)`.
        """

        def step(states, xt):
            new_states = []
            for cell, state in zip(self.cells, states):
                xt = cell(xt, state)
                new_states.append(xt)
                xt = self._hidden(xt)
            return tuple(new_states), xt

        _, xt = jax.lax.scan(step, self._init_state(), x)
        out = jax.vmap(self.out)(xt)
        if self.activation:
            return jax.nn.sigmoid(out)
        return out


class TimeGAN(eqx.Module):
    """Inference wrapper combining trained TimeGAN sub-networks for synthetic sequence generation.

    Maps uniform random noise sequences through the latent generator and recovery network
    to synthesize realistic multivariate time series (Yoon et al., 2019).

    Attributes:
        recovery: Trained `RNNBlock` mapping latent representations back to feature space.
        generator: Trained `RNNBlock` mapping uniform noise sequences into latent space.
        supervisor: Trained `RNNBlock` capturing stepwise latent temporal dynamics.
        in_channels: Feature dimensionality of generated sequences (`feat_dim`).
        seq_len: Temporal length of generated sequences.
    """

    recovery: RNNBlock
    generator: RNNBlock
    in_channels: int = eqx.field(static=True)
    seq_len: int = eqx.field(static=True)

    def __init__(
        self,
        recovery: RNNBlock,
        generator: RNNBlock,
        supervisor: RNNBlock,
        seq_len: int,
    ) -> None:
        """Initializes the TimeGAN inference module.

        Args:
            recovery: Trained recovery `RNNBlock` (`hidden_size -> feat_dim`).
            generator: Trained generator `RNNBlock` (`feat_dim -> hidden_size`).
            supervisor: Trained supervisor `RNNBlock` (`hidden_size -> hidden_size`).
            seq_len: Temporal length of sequences to generate.
        """
        self.recovery = recovery
        self.generator = generator
        self.supervisor = supervisor
        self.in_channels = generator.in_channels
        self.seq_len = seq_len

    def noise(self, key: PRNGKeyArray, n: int) -> Array:
        """Samples a batch of uniform random noise sequences in $[0, 1)$.

        Args:
            key: JAX PRNG key for random sampling.
            n: Batch size (number of noise sequences to sample).

        Returns:
            Uniform noise array of shape `(n, seq_len, in_channels)`.
        """
        return jax.random.uniform(key, (n, self.seq_len, self.in_channels))

    def __call__(self, x: Array, *, key: PRNGKeyArray) -> Array:
        """Synthesizes a single multivariate time series from a noise sequence.

        Args:
            x: Input random noise sequence of shape `(seq_len, in_channels)`.
            key: JAX PRNG key (kept for uniform model interface compatibility).

        Returns:
            Generated time series array of shape `(seq_len, in_channels)`.
        """
        e_hat = self.generator(x)
        return self.recovery(e_hat)

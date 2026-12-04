"""Post-hoc RNN sequence evaluator architecture for TimeGAN discriminative and predictive scores.

Based on the paper:
    Jinsung Yoon, Daniel Jarrett, and Mihaela van der Schaar,
    "Time-series Generative Adversarial Networks,"
    in *Advances in Neural Information Processing Systems (NeurIPS)*, 2019.
    Link: https://papers.nips.cc/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray


class RNNEval(eqx.Module):
    """Recurrent neural network evaluator supporting GRU and LSTM cells.

    Used for post-hoc TimeGAN evaluation: returns final-step classification logits/probabilities
    (`__call__`) for the discriminative score, and per-timestep next-step predictions
    (`sequence`) for the predictive score.

    Attributes:
        cell: Recurrent cell (`eqx.nn.GRUCell` or `eqx.nn.LSTMCell`).
        out: Linear projection mapping hidden states to `out_size`.
        cell_type: Recurrent architecture identifier (`"gru"` or `"lstm"`).
        hidden_size: Dimensionality of the recurrent hidden state.
    """

    cell: eqx.nn.GRUCell | eqx.nn.LSTMCell
    out: eqx.nn.Linear
    cell_type: str = eqx.field(static=True)
    hidden_size: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        hidden_size: int,
        out_size: int,
        cell_type: str = "gru",
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Initializes the RNNEval module.

        Args:
            in_channels: Number of input features per timestep.
            hidden_size: Number of hidden units in the recurrent cell.
            out_size: Number of output features/logits.
            cell_type: Type of recurrent cell (`"gru"` or `"lstm"`).
            key: JAX PRNG key for initializing cell and output projection weights.

        Raises:
            ValueError: If `cell_type` is not `"gru"` or `"lstm"`.
        """
        subkey1, subkey2 = jax.random.split(key)
        cells = {"gru": eqx.nn.GRUCell, "lstm": eqx.nn.LSTMCell}
        if cell_type not in cells:
            raise ValueError(
                f"cell_type must be one of {list(cells)}, got {cell_type!r}"
            )
        self.cell = cells[cell_type](in_channels, hidden_size, key=subkey1)
        self.out = eqx.nn.Linear(hidden_size, out_size, key=subkey2)
        self.cell_type = cell_type
        self.hidden_size = hidden_size

    def _init_state(self) -> tuple[Array, Array] | Array:
        """Creates a zero-initialized hidden (and cell, for LSTM) state."""
        h = jnp.zeros(self.hidden_size, dtype=jnp.float32)
        return (h, h) if self.cell_type == "lstm" else h

    def _hidden(
        self, state: tuple[Array, Array] | Array
    ) -> tuple[Array, Array] | Array:
        """Extracts the hidden state vector `h` from a GRU array or LSTM `(h, c)` tuple."""
        return state[0] if self.cell_type == "lstm" else state

    def _scan(self, x: Array) -> Array:
        """Unrolls the recurrent cell across a sequence `x` via `jax.lax.scan`.

        Args:
            x: Input sequence array of shape `(seq_len, in_channels)`.

        Returns:
            Hidden state trajectory of shape `(seq_len, hidden_size)`.
        """

        def step(state, xt):
            state = self.cell(xt, state)
            return state, self._hidden(state)

        _, hs = jax.lax.scan(step, self._init_state(), x)  # hs: (T, hidden)
        return hs

    def sequence(self, x: Array) -> Array:
        """Computes per-timestep outputs for next-step sequence prediction.

        Args:
            x: Input sequence array of shape `(seq_len, in_channels)`.

        Returns:
            Output sequence array of shape `(seq_len, out_size)`.
        """
        return jax.vmap(self.out)(self._scan(x))

    def __call__(self, x: Array) -> tuple[Array, Array]:
        """Computes final-timestep classification logits and sigmoid probabilities.

        Args:
            x: Input sequence array of shape `(seq_len, in_channels)`.

        Returns:
            A 2-tuple `(logits, prob)` each of shape `(out_size,)`.
        """
        logits = self.out(self._scan(x)[-1])
        return logits, jax.nn.sigmoid(logits)

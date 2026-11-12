import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray


class RNNEval(eqx.Module):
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
    ):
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

    def _init_state(self):
        h = jnp.zeros(self.hidden_size, dtype=jnp.float32)
        return (h, h) if self.cell_type == "lstm" else h

    def _hidden(self, state):
        return state[0] if self.cell_type == "lstm" else state

    def _scan(self, x):
        def step(state, xt):
            state = self.cell(xt, state)
            return state, self._hidden(state)

        _, hs = jax.lax.scan(step, self._init_state(), x)  # hs: (T, hidden)
        return hs

    def sequence(self, x: Array):
        """Per-timestep outputs, for the predictor. (T, out_size)"""
        return jax.vmap(self.out)(self._scan(x))

    def __call__(self, x: Array):
        """One output per sequence, for the discriminator."""
        logits = self.out(self._scan(x)[-1])
        return logits, jax.nn.sigmoid(logits)

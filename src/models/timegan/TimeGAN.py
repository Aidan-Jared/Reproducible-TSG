import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray


class RNNBlock(eqx.Module):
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
    ):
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

    def _init_state(self):
        h = jnp.zeros(self.hidden_size, dtype=jnp.float32)
        return tuple((h, h) if self.cell_type == "lstm" else h for _ in self.cells)

    def _hidden(self, state):
        return state[0] if self.cell_type == "lstm" else state

    def __call__(self, x: Array):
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
    recovery: RNNBlock
    generator: RNNBlock
    supervisor: RNNBlock

    in_channels: int = eqx.field(static=True)
    seq_len: int = eqx.field(static=True)

    def __init__(
        self,
        recovery: RNNBlock,
        generator: RNNBlock,
        supervisor: RNNBlock,
        seq_len: int,
    ):
        self.recovery = recovery
        self.generator = generator
        self.supervisor = supervisor
        self.in_channels = generator.in_channels
        self.seq_len = seq_len

    def noise(self, key: PRNGKeyArray, n: int):
        return jax.random.uniform(key, (n, self.seq_len, self.in_channels))

    def __call__(self, x: Array, *, key: PRNGKeyArray) -> Array:
        e_hat = self.generator(x)
        e_hat = self.supervisor(e_hat)
        return self.recovery(e_hat)

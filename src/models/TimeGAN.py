import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray


class RNNBlock(eqx.Module):
    cells: tuple
    out: eqx.nn.Linear
    cell_type: str = eqx.field(static=True)
    hidden_size: int = eqx.field(static=True)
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

    def _init_state(self):
        h = jnp.zeros(self.hidden_size, dtype=jnp.float32)
        return (h, h) if self.cell_type == "lstm" else h

    def _hidden(self, state):
        return state[0] if self.cell_type == "lstm" else state

    def __call__(self, x: Array):
        T = x.shape[0]

        def step(states, xt):
            new_states = []
            for cell, state in zip(self.cells, states):
                xt = cell(xt, state)
                new_states.append(xt)
                xt = self._hidden(xt)
            return tuple(new_states), xt

        _, xt = jax.lax.scan(step, self._init_state, x)
        out = jax.vmap(self.out)(xt)
        if self.activation:
            return jax.nn.sigmoid(out)
        return out


class TimeGAN(eqx.Module):
    embedder: RNNBlock
    recovery: RNNBlock
    generator: RNNBlock
    supervisor: RNNBlock
    discriminator: RNNBlock

    def __init__(
        self,
        in_channels: int,
        hidden_size: int,
        num_layers: int,
        out_size: int,
        cell_type: str = "gru",
        *,
        key: PRNGKeyArray,
    ):
        keys = jax.random.split(key, 5)
        self.embedder = RNNBlock(
            in_channels=in_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            out_size=hidden_size,
            cell_type=cell_type,
            key=keys[0],
        )

        self.recovery = RNNBlock(
            in_channels=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            out_size=in_channels,
            cell_type=cell_type,
            key=key[1],
        )

        self.generator = RNNBlock(
            in_channels=in_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            out_size=hidden_size,
            cell_type=cell_type,
            key=key[2],
        )

        self.supervisor = RNNBlock(
            in_channels=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers - 1 if num_layers > 1 else 1,
            out_size=hidden_size,
            cell_type=cell_type,
            key=key[3],
        )

        self.discriminator = RNNBlock(
            in_channels=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            out_size=out_size,
            cell_type=cell_type,
            key=key[4],
        )

    def __call__(self, x: Array, *, key: PRNGKeyArray):
        # embedding
        H = jax.nn.sigmoid(self.embedder(x))
        X_tilde = jax.nn.sigmoid(self.recovery(H))

        # generator
        z = jax.random.uniform(key, shape=x.shape)
        E_hat = jax.nn.sigmoid(self.generator(z))
        H_hat = jax.nn.sigmoid(self.supervisor(E_hat))
        H_hat_s = jax.nn.sigmoid(self.supervisor(H))

        # syn data
        X_hat = jax.nn.sigmoid(self.recovery(H_hat))

        # discriminator
        Y_fake = self.discriminator(H_hat)
        Y_real = self.discriminator(H)
        Y_fake_e = self.discriminator(E_hat)
        return H, X_tilde, H_hat_s, X_hat, Y_fake, Y_real, Y_fake_e

from collections.abc import Callable

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
from equinox import nn
from jaxtyping import Array, PRNGKeyArray

SOLVERS = {
    "dopri5": dfx.Dopri5,
    "dopri8": dfx.Dopri8,
    "tsit5": dfx.Tsit5,
    "bosh3": dfx.Bosh3,
    "euler": dfx.Euler,
    "midpoint": dfx.Midpoint,
    "heun": dfx.Heun,
}
ADAPTIVE = {"dopri5", "dopri8", "tsit5", "bosh3", "heun"}


class ODEFunc(eqx.Module):
    net: eqx.Module
    backwards: bool = eqx.field(static=True)

    def __init__(self, net: eqx.Module, backward: bool = False):
        self.net = net
        self.backwards = backward

    def __call__(self, t: Array, y: Array):
        out = self.net(y)
        return -out if self.backwards else out


class DiffeqSolver(eqx.Module):
    ode_func: eqx.Module
    method: str = eqx.field(static=True)
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    dt0: float | None = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)

    def __init__(
        self, ode_func, method="dopri5", rtol=1e-4, atol=1e-5, dt0=None, max_steps=4096
    ):
        self.ode_func = ode_func
        self.method = method
        self.rtol = rtol
        self.atol = atol
        self.dt0 = dt0
        self.max_steps = max_steps

    def _controller(self):
        if self.method in ADAPTIVE:
            return dfx.PIDController(rtol=self.rtol, atol=self.atol)
        return dfx.ConstantStepSize()

    def _solve(self, y0, t0, t1, dt0, saveat):
        term = dfx.ODETerm(lambda t, y, args: self.ode_func(t, y))
        return dfx.diffeqsolve(
            term,
            SOLVERS[self.method](),
            t0=t0,
            t1=t1,
            dt0=dt0,
            y0=y0,
            stepsize_controller=self._controller(),
            saveat=saveat,
            max_steps=self.max_steps,
        ).ys

    def __call__(self, y0: Array, ts: Array) -> Array:  # [L], [T] -> [T, L]
        dt0 = self.dt0
        if dt0 is None and self.method not in ADAPTIVE:
            dt0 = (ts[-1] - ts[0]) / (ts.shape[0] - 1)
        return self._solve(y0, ts[0], ts[-1], dt0, dfx.SaveAt(ts=ts))

    def solve_between(self, y0: Array, t0, t1, dt0=None) -> Array:  # -> [L]
        dt0 = dt0 if dt0 is not None else self.dt0
        return self._solve(y0, t0, t1, dt0, dfx.SaveAt(t1=True))[0]


class Net(eqx.Module):
    layers: nn.MLP

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        n_layers: int = 1,
        n_units: int = 100,
        act: Callable = jax.nn.tanh,
        *,
        key: PRNGKeyArray,
    ):
        self.layers = nn.MLP(
            in_size=n_inputs,
            out_size=n_outputs,
            width_size=n_units,
            depth=n_layers + 1,
            activation=act,
            key=key,
        )

    def __call__(self, x: Array) -> Array:
        return self.layers(x)


class GRU_unit(eqx.Module):
    update_gate: nn.MLP
    reset_gate: nn.MLP
    new_sate_net: nn.MLP

    def __init__(
        self, latent_dim: int, input_dim: int, n_units: int = 100, *, key: PRNGKeyArray
    ):
        k1, k2, k3 = jax.random.split(key, 3)
        self.update_gate = nn.MLP(
            in_size=latent_dim * 2 + input_dim,
            out_size=latent_dim,
            width_size=n_units,
            depth=1,
            activation=jax.nn.tanh,
            final_activation=jax.nn.sigmoid,
            key=k1,
        )

        self.reset_gate = nn.MLP(
            in_size=latent_dim * 2 + input_dim,
            out_size=latent_dim,
            width_size=n_units,
            depth=1,
            activation=jax.nn.tanh,
            final_activation=jax.nn.sigmoid,
            key=k2,
        )

        self.new_sate_net = nn.MLP(
            in_size=latent_dim * 2 + input_dim,
            out_size=latent_dim * 2,
            width_size=n_units,
            depth=1,
            activation=jax.nn.tanh,
            final_activation=jax.nn.identity,
            key=k3,
        )

    def __call__(
        self, y_mean: Array, y_std: Array, x: Array, masked_update: bool = True
    ) -> tuple[Array, Array]:
        L = y_mean.shape[-1]
        h = jnp.concat([y_mean, y_std, x])
        update = self.update_gate(h)
        reset = self.reset_gate(h)
        concat = jnp.concat([y_mean * reset, y_std * reset, x])

        new = self.new_sate_net(concat)
        new_state, new_std = new[:L], jnp.abs(new[:L])

        new_y = (1 - update) * new_state + update * y_mean

        new_y_std = (1 - update) * new_std + update * y_std

        if masked_update:
            mask = (x[x.shape[-1] // 2 :].sum() > 0).astype(jnp.float32)

            new_y = mask * new_y + (1 - mask) * y_mean
            new_y_std = mask * new_y_std + (1 - mask) * y_std
        return new_y, jnp.abs(new_y_std)


class RNNEncoder(eqx.Module):
    GRU_update: GRU_unit
    transform: nn.MLP
    solver: None | DiffeqSolver
    latent_dim: int = eqx.field(static=True)
    z0_dim: int = eqx.field(static=True)

    def __init__(
        self,
        latent_dim: int,
        input_dim: int,
        n_gru_units: int = 100,
        z0_dim: int | None = None,
        solver: None | DiffeqSolver = None,
        *,
        key: PRNGKeyArray,
    ):
        k1, k2 = jax.random.split(key)
        self.GRU_update = GRU_unit(latent_dim, input_dim, n_units=n_gru_units, key=k1)

        if z0_dim is None:
            z0_dim = latent_dim

        self.latent_dim = latent_dim
        self.z0_dim = z0_dim

        self.transform = nn.MLP(
            in_size=latent_dim * 2,
            out_size=z0_dim * 2,
            width_size=100,
            depth=1,
            activation=jax.nn.tanh,
            final_activation=jax.nn.identity,
            key=k2,
        )

        self.solver = solver

    def _ode(self, data: Array, time_steps: Array) -> tuple[Array, Array, Array]:
        assert self.solver is not None
        ode = self.solver

        xs = data[::-1]
        ts = time_steps[::-1]
        min_step = (time_steps[-1] - time_steps[0]) / 50

        def step(carry: tuple[Array, Array, Array], inp: tuple[Array, Array]):
            y, std, t_prev = carry
            x_i, t_i = inp
            y_ode = ode.solve_between(y, t_prev, t_i, dt0=-min_step)
            y, std = self.GRU_update(y_ode, std, x_i)
            return (y, std, t_i), y

        init = (
            jnp.zeros(self.latent_dim),
            jnp.zeros(self.latent_dim),
            ts[0] + 0.01,
        )

        (y, std, _), latent_ys = jax.lax.scan(step, init, (xs, ts))
        return y, std, latent_ys

    def __call__(self, data: Array, time_steps: Array) -> tuple[Array, Array]:
        if time_steps.shape[0] == 1:
            z = jnp.zeros((self.latent_dim), dtype=jnp.float32)
            last_yi, last_yi_std = self.GRU_update(z, z, data[0])
        else:
            last_yi, last_yi_std, _ = self._ode(data, time_steps)

        out = self.transform(jnp.concat((last_yi, last_yi_std)))

        return out[: self.z0_dim], jnp.abs(out[self.z0_dim :])


class Decoder(eqx.Module):
    layer: nn.Linear

    def __init__(self, latent_dim: int, input_dim: int, *, key: PRNGKeyArray):
        self.layer = nn.Linear(latent_dim, input_dim, key=key)

    def __call__(self, x: Array) -> Array:
        return self.layer(x)


class LatentODE(eqx.Module):
    encoder: RNNEncoder
    diffeq_solver: DiffeqSolver
    decoder: Decoder
    latent_dim: int = eqx.field(static=True)
    n_traj_samples: int = eqx.field(static=True)

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        n_rec_dims: int,
        gen_layers: int,
        rec_layers: int,
        n_units: int,
        enc_input_dims: int,
        n_gru_units: int,
        n_traj_samples: int,
        *,
        key: PRNGKeyArray,
        **kwargs,
    ):
        self.latent_dim = latent_dim
        self.n_traj_samples = n_traj_samples
        k1, k2, k3, k4 = jax.random.split(key, 4)
        net = init_model(
            Net(n_rec_dims, n_rec_dims, n_layers=rec_layers, n_units=n_units, key=k1),
            key=k1,
        )
        ode_func1 = ODEFunc(net)
        z0_diffeq = DiffeqSolver(
            ode_func=ode_func1, method="euler", rtol=1e-3, atol=1e-4
        )
        self.encoder = init_model(
            RNNEncoder(
                n_rec_dims,
                enc_input_dims,
                z0_dim=latent_dim,
                solver=z0_diffeq,
                n_gru_units=n_gru_units,
                key=k2,
            ),
            k2,
        )

        self.decoder = init_model(Decoder(latent_dim, input_dim, key=k3), k3)

        gen_net = Net(
            latent_dim, latent_dim, n_layers=gen_layers, n_units=n_units, key=k4
        )
        ode_func2 = ODEFunc(gen_net)
        self.diffeq_solver = DiffeqSolver(
            ode_func2, method="dopri5", rtol=1e-3, atol=1e-4
        )

    def get_reconstruction(
        self,
        time_steps: Array,
        truth: Array,
        truth_timesteps: Array,
        mask: None | Array = None,
        n_traj_samples: int = 3,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Array, Array, Array, Array]:
        if mask is None:
            mask = jnp.ones_like(truth)
        truth_w_mask = jnp.concatenate((truth, mask), -1)

        first_point_mu, first_point_std = self.encoder(truth_w_mask, truth_timesteps)

        z0 = first_point_mu + first_point_std * jax.random.normal(
            key, (n_traj_samples, *first_point_mu.shape)
        )

        sol = jax.vmap(self.diffeq_solver, in_axes=(0, None))(z0, time_steps)

        pred_x = jax.vmap(jax.vmap(self.decoder))(sol)

        return pred_x, first_point_mu, first_point_std, z0

    def noise(self, key: PRNGKeyArray, n: int) -> Array:
        """Samples a batch of normal random noise sequences in $[0, 1)$.

        Args:
            key: JAX PRNG key for random sampling.
            n: Batch size (number of noise sequences to sample).

        Returns:
            normal noise array of shape `(n, seq_len)`.
        """
        return jax.random.normal(
            key, (n, self.n_traj_samples, self.latent_dim)
        )  # [S, L]

    def __call__(self, z0: Array, *, key: PRNGKeyArray) -> Array:
        ts = jnp.arange(0, z0.shape[0], dtype=jnp.float32) / z0.shape[0]
        sol = jax.vmap(self.diffeq_solver, in_axes=(0, None))(z0, ts)  # [S, T, L]
        return jax.vmap(jax.vmap(self.decoder))(sol)  # [S, T, D]


def weight_init(layer: nn.Linear, key: PRNGKeyArray, std: float = 0.1):
    new_weight = jax.random.normal(key, layer.weight.shape) * std

    layer = eqx.tree_at(lambda l: l.weight, layer, new_weight)

    if layer.bias is not None:
        layer = eqx.tree_at(lambda l: l.bias, layer, jnp.zeros_like(layer.bias))
    return layer


def init_model(model: eqx.Module, key: PRNGKeyArray, std: float = 0.1):
    is_lin = lambda x: isinstance(x, nn.Linear)
    get_weights = lambda m: [
        x for x in jax.tree_util.tree_leaves(m, is_leaf=is_lin) if is_lin(x)
    ]

    weights = get_weights(model)

    keys = jax.random.split(key, len(weights))

    new_weights = [weight_init(layer, k) for layer, k in zip(weights, keys)]

    return eqx.tree_at(get_weights, model, new_weights)

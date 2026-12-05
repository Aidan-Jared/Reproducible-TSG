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
        grad = jnp.vectorize(self.net, signature="(d)->(d)")(y)
        return -grad if self.backwards else grad


class DiffeqSolver(eqx.Module):
    ode_func: eqx.Module
    method: str = eqx.field(static=True)
    latents: int | None = eqx.field(static=True)
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    dt0: float | None = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)

    def __init__(
        self,
        ode_func: eqx.Module,
        method: str = "dopri5",
        latents: None | int = None,
        rtol: float = 1e-4,
        atol: float = 1e-5,
        dt0: None | float = None,
        max_steps: int = 4096,
    ):
        self.ode_func = ode_func
        self.method = method
        self.latents = latents
        self.rtol = rtol
        self.atol = atol
        self.dt0 = dt0
        self.max_steps = max_steps

    def _solve(self, func: eqx.Module, y0: Array, ts: Array):
        term = dfx.ODETerm(lambda t, y, args: func(t, y))  # ty: ignore[not-callable]
        solver = SOLVERS[self.method]()

        if self.method in ADAPTIVE:
            controller = dfx.PIDController(rtol=self.rtol, atol=self.atol)
        else:
            controller = dfx.ConstantStepSize()

        sol = dfx.diffeqsolve(
            term,
            solver,
            t0=ts[0],
            t1=ts[-1],
            dt0=self.dt0,
            y0=y0,
            stepsize_controller=controller,
            max_steps=self.max_steps,
        )

        return jnp.transpose(sol.ys, (1, 2, 0, 3))

    def __call__(self, first_point: Array, time_steps: Array):
        n_traj_samples, n_traj, _ = first_point.shape

        pred_y = self._solve(self.ode_func, first_point, time_steps)

        assert pred_y.shape[0] == n_traj_samples
        assert pred_y.shape[1] == n_traj
        return pred_y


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
            final_activation=nn.Identity,
            key=k2,
        )

    def __call__(
        self, y_mean: Array, y_std: Array, x: Array, masked_update: bool = True
    ) -> tuple[Array, Array]:
        y_concat = jnp.concat([y_mean, y_std, x], axis=-1)
        update = self.update_gate(y_concat)
        reset = self.reset_gate(y_concat)
        concat = jnp.concat([y_mean * reset, y_std * reset, x], axis=-1)

        new = self.new_sate_net(concat)
        shape = new.shape[-1] // 2
        new_state, new_std = new[:, :shape], jnp.abs(new[:, shape:])

        new_y = (1 - update) * new_state + update * y_mean

        new_y_std = (1 - update) * new_std + update * y_std

        if masked_update:
            n = x.shape[-1] // 2
            mask = x[:, n:]
            mask = (jnp.sum(mask, -1, keepdims=True) > 0).astype(jnp.float32)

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
            in_size=latent_dim * 2 + input_dim,
            out_size=z0_dim * 2,
            width_size=100,
            depth=1,
            activation=jax.nn.tanh,
            final_activation=nn.Identity,
            key=k2,
        )

        self.solver = solver

    def _ode(self, data: Array, time_steps: Array) -> tuple[Array, Array, Array]:
        assert self.solver is not None
        t0 = time_steps[-1]
        n_traj, n_tp, n_dims = data.shape

        prev_y = jnp.zeros((1, n_traj, self.latent_dim), dtype=jnp.float32)
        prev_std = jnp.zeros((1, n_traj, self.latent_dim), dtype=jnp.float32)

        prev_t = t0 + 0.01
        t_i = t0

        interval = time_steps[-1] - time_steps[0]

        minimum = interval / 50

        latent_yis = []

        def true(p_T, T):
            assert self.solver is not None
            # time_points = jnp.stack((p_T, T))
            inc = self.solver.ode_func(p_T, T) * (T - p_T)  # ty: ignore[not-callable]

            return jnp.stack((prev_y, prev_y + inc), axis=2)

        def false(p_T, T):
            assert self.solver is not None
            n_intermediate_tp = max(
                jnp.array(2), ((p_T - T) / minimum).astype(jnp.int32)
            )

            time_points = jnp.linspace(p_T, T, n_intermediate_tp)  # ty: ignore[no-matching-overload]

            return self.solver(prev_y, time_points)

        for i in range(time_steps.shape[0]):
            ode_sol = jax.lax.cond(
                jnp.any(prev_t - t_i) < minimum, true, false, prev_t, t_i
            )

            yi_ode = ode_sol[:, :, -1, :]
            xi = jnp.expand_dims(data[:, i, :], 0)

            yi, yi_std = self.GRU_update(yi_ode, prev_std, xi)

            prev_y = yi
            prev_std = yi_std

            prev_t = time_steps[i]
            t_i = time_steps[i - i]
            latent_yis.append(yi)

        latents_ys = jnp.stack(latent_yis, 1)

        return yi, yi_std, latents_ys

    def __call__(self, data: Array, time_steps: Array) -> tuple[Array, Array]:
        n_traj, n_tp, n_dims = data.shape

        if time_steps.shape[0] == 1:
            prev_y = jnp.zeros((1, n_traj, self.latent_dim), dtype=jnp.float32)
            prev_std = jnp.zeros((1, n_traj, self.latent_dim), dtype=jnp.float32)
            xi = jnp.expand_dims(data[:, 0, :], 0)
            lasy_yi, last_yi_std = self.GRU_update(prev_y, prev_std, xi)
        else:
            last_yi, last_yi_std, _ = self._ode(data, time_steps)

        means_z0 = last_yi.reshape(1, n_traj, self.latent_dim)
        std_z0 = last_yi_std.reshape(1, n_traj, self.latent_dim)

        transform = self.transform(jnp.concat((means_z0, std_z0), axis=-1))

        dim = transform.shape[-1] // 2

        mean_z0 = transform[:, :, :dim]
        std_z0 = transform[:, :, dim:]

        return mean_z0, jnp.abs(std_z0)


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

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        n_rec_dims: int,
        gen_layers: int,
        rec_layers: int,
        n_units: int,
        enc_input_dims: int,
        z0_dim: int,
        n_gru_units: int,
        *,
        key: PRNGKeyArray,
        **kwargs,
    ):
        self.latent_dim = latent_dim
        k1, k2, k3, k4 = jax.random.split(key, 4)
        net = init_model(
            Net(n_rec_dims, n_rec_dims, n_layers=rec_layers, n_units=n_units, key=k1),
            key=k1,
        )
        ode_func1 = ODEFunc(net)
        z0_diffeq = DiffeqSolver(
            ode_func=ode_func1, method="euler", latents=latent_dim, rtol=1e-3, atol=1e-4
        )
        self.encoder = init_model(
            RNNEncoder(
                n_rec_dims,
                enc_input_dims,
                z0_dim=z0_dim,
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
            ode_func2, method="dopri5", latents=latent_dim, rtol=1e-3, atol=1e-4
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
        truth_w_mask = truth
        if mask is not None:
            truth_w_mask = jnp.concatenate((truth, mask), -1)

        first_point_mu, first_point_std = self.encoder(truth_w_mask, truth_timesteps)

        mean_z0 = first_point_mu.repeat(jnp.array([n_traj_samples, 1, 1]))
        sigma_z0 = first_point_std.repeat(jnp.array([n_traj_samples, 1, 1]))
        first_point_enc = sample_standard_gaussian(mean_z0, sigma_z0, key=key)

        sol_y = self.diffeq_solver(first_point_enc, time_stpes)

        pred_x = self.decoder(sol_y)

        return pred_x, first_point_mu, first_point_std, first_point_enc

    def sample_traj_from_prior(
        self, time_steps: Array, n_traj_samples: int = 1, *, key: PRNGKeyArray
    ) -> Array:
        starting_point = jax.random.normal(
            key, shape=(n_traj_samples, 1, self.latent_dim)
        ).squeeze(-1)

        sol_y = self.diffeq_solver(starting_point, time_steps)

        return self.decoder(sol_y)


def sample_standard_gaussian(mu: Array, sigma: Array, *, key: PRNGKeyArray) -> Array:
    r = jax.random.normal(key, mu.shape)
    return r * sigma * mu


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

import equinox as eqx
import jax
import jax.numpy as jnp
from einops import rearrange
from equinox import nn
from jaxtyping import Array, PRNGKeyArray, PyTree
from opt_einsum import contract

from .kernel import SSKernel
from .kernel import step as ssm_step

_ACTS = {
    None: lambda x, axis: x,
    "identity": lambda x, axis: x,
    "linear": lambda x, axis: x,
    "gelu": lambda x, axis: jax.nn.gelu(x, approximate=False),  # torch GELU is exact
    "silu": lambda x, axis: jax.nn.silu(x),
    "tanh": lambda x, axis: jnp.tanh(x),
    "relu": lambda x, axis: jax.nn.relu(x),
    "sigmoid": lambda x, axis: jax.nn.sigmoid(x),
    "glu": lambda x, axis: jax.nn.glu(x, axis),
}


def act(x, name, axis=-1):
    return _ACTS[name](x, axis)


class LinearActivation(eqx.Module):
    layer: nn.Linear | nn.Conv1d
    activate: bool = eqx.field(static=True)
    activation: str | None = eqx.field(static=True)
    transposed: bool = eqx.field(static=True)

    def __init__(
        self,
        d_input: int,
        d_output: int,
        bias: bool = True,
        transposed: bool = False,
        activate: bool = True,
        activation: str | None = None,
        *,
        key: PRNGKeyArray,
    ):
        self.activate = activate
        self.activation = activation
        self.transposed = transposed
        if activation == "glu":
            d_output *= 2
        self.layer = (
            nn.Conv1d(d_input, d_output, kernel_size=1, use_bias=bias, key=key)
            if transposed
            else nn.Linear(d_input, d_output, use_bias=bias, key=key)
        )

    def __call__(self, x: Array) -> Array:
        x = self.layer(x) if self.transposed else jax.vmap(self.layer)(x)
        if self.activate:
            x = act(x, self.activation, axis=0 if self.transposed else -1)
        return x


class DroputNd(eqx.Module):
    inference: bool
    p: float = eqx.field(static=True)
    tie: bool = eqx.field(static=True)
    transposed: bool = eqx.field(static=True)

    def __init__(self, p: float = 0.5, tie: bool = True, transposed: bool = True):
        self.p = p
        self.tie = tie
        self.transposed = transposed
        self.inference = False

    def __call__(
        self, x: Array, *, key: PRNGKeyArray, inference: bool | None = None
    ) -> Array:
        if inference is None:
            inference = self.inference
        if not inference:
            if not self.transposed:
                x = rearrange(x, "d ... -> ... d")
            mask_shape = x.shape[:1] + (1,) * (x.ndim - 1) if self.tie else x.shape
            mask = jax.random.uniform(key, shape=mask_shape) < 1 - self.p
            x = x * mask * (1.0 / (1 - self.p))
            if not self.transposed:
                x = rearrange(x, "...d -> d ...")
        return x


class S4(eqx.Module):
    input_layer: LinearActivation | nn.Identity
    input_gate: LinearActivation | None
    output_gate: LinearActivation | None
    output_layer: LinearActivation
    transposed: bool = eqx.field(static=True)
    D: Array
    kernel: SSKernel
    hyper_act: str | None = eqx.field(static=True)
    dropout: nn.Dropout | DroputNd
    L: int | None = eqx.field(static=True)
    activation: str = eqx.field(static=True)

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        L: int | None = None,
        channels: int = 1,
        dropout: float = 0.0,
        tie_dropout: bool = False,
        bottleneck: int | None = None,
        gate: int | None = None,
        transposed: bool = True,
        hyper_act: str | None = None,
        activation: str = "gelu",
        postact: str = "glu",
        *,
        key: PRNGKeyArray,
        **kwargs,
    ):
        H = d_model // bottleneck if bottleneck else d_model
        c = channels
        self.transposed = transposed
        self.L = L
        self.activation = activation

        if bottleneck is not None:
            key, subkey = jax.random.split(key)
            self.input_layer = LinearActivation(
                d_model, H, transposed, activation=activation, key=subkey
            )
        else:
            self.input_layer = nn.Identity()

        if gate is not None:
            key, k1, k2 = jax.random.split(key, 3)
            self.input_gate = LinearActivation(
                d_model, d_model * gate, transposed, activation=activation, key=k1
            )
            self.output_gate = LinearActivation(
                d_model * gate, d_model, transposed, activation=activation, key=k2
            )
        else:
            self.input_gate = self.output_gate = None

        self.hyper_act = hyper_act
        if self.hyper_act is not None:
            channels *= 2

        k1, k2, k3 = jax.random.split(key, 3)
        self.D = jax.random.normal(k1, (channels, d_model))

        self.kernel = SSKernel(H, d_state, L, channels=channels, key=k2, **kwargs)

        self.dropout = DroputNd(dropout) if tie_dropout else nn.Dropout(dropout)

        self.output_layer = LinearActivation(
            H * c,
            d_model * (1 if gate is None else gate),
            transposed=transposed,
            activation=postact,
            key=k3,
        )

    def __call__(
        self,
        u: Array,
        state: Array | None = None,
        rate: float = 1.0,
        lenghts: int | Array | None = None,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Array, Array | None]:

        if not self.transposed:
            u = u.T
        L = u.shape[-1]
        if lenghts is not None and lenghts != L:
            u = u * (jnp.arange(L) < lenghts)

        if self.input_gate is not None:
            v = self.input_gate(u)
        else:
            v = 1.0

        u = self.input_layer(u)

        L_ker = L if self.L is None else min(L, round(self.L / rate))

        k, k_state = self.kernel(
            L=L_ker, rate=rate, state=None if state is None else state[None]
        )

        n = L_ker + L

        y = jnp.fft.irfft(jnp.fft.rfft(u, n)[None] * jnp.fft.rfft(k, n), n)[
            ..., :L
        ]  # (C,H,L)

        y = y + u[None] * self.D[..., None]

        if state is not None and k_state is not None:
            y = y + k_state[0]
            next_state = jax.lax.stop_gradient(self.kernel.forward_state)(u, state)
        else:
            next_state = None

        if self.hyper_act is not None:
            y, yh = rearrange(y, "(s c) h l -> s c h l", s=2)
            y = act(yh, self.hyper_act) * y

        y = rearrange(y, "c h l -> (c h) l")

        y = act(y, self.activation)
        y = self.dropout(y, key=key)

        if not self.transposed:
            y = y.T
        y = self.output_layer(y)
        if self.output_gate is not None:
            y = self.output_gate(y * (v if self.transposed else v.T))  # ty: ignore[missing-union-attribute]

        return y, next_state

    def setup_step(self) -> tuple[Array, Array]:
        return self.kernel.kernel.setup_step()

    def default_state(self) -> Array:
        H, N = self.kernel.kernel.H, self.kernel.kernel.N
        return jnp.zeros((H, 2 * N), jnp.complex64)

    def step(
        self, u: Array, state: Array, cache: tuple[Array, Array, Array]
    ) -> tuple[Array, Array]:
        dA, dB, dC = cache
        y, next_state = ssm_step(dA, dB, dC, u, state)
        y = y + u[None] * self.D
        y = act(rearrange(y, "c h -> (c h)"), self.activation)
        if self.transposed:
            y = self.output_layer(y[:, None])[:, 0]
        else:
            y = self.output_layer(y[None])[0]
        return y, next_state


class S4Model(eqx.Module):
    encoder: nn.Linear
    layers: PyTree[tuple[S4, nn.LayerNorm, nn.Dropout]]
    prenorm: bool = eqx.field(static=True)
    d_state: int = eqx.field(static=True)
    d_model: int = eqx.field(static=True)
    n_layers: int = eqx.field(static=True)

    def __init__(
        self,
        d_input: int,
        d_state: int,
        d_model: int = 256,
        n_layers: int = 4,
        dropout: float = 0.2,
        prenorm: bool = False,
        L: int | None = None,
        *,
        key: PRNGKeyArray,
        **kwargs,
    ):
        key, subkey = jax.random.split(key)
        self.encoder = nn.Linear(d_input, d_model, key=subkey)
        self.prenorm = prenorm
        self.d_state = d_state
        self.d_model = d_model
        self.n_layers = n_layers

        def make_block(k):
            s4_layer = S4(
                d_model, d_state, L=L, dropout=dropout, transposed=True, key=k
            )
            norm = nn.LayerNorm(d_model)
            drop_layer = nn.Dropout(dropout)
            return (s4_layer, norm, drop_layer)

        keys = jax.random.split(key, n_layers)
        self.layers = jax.vmap(make_block)(keys)

    def __call__(self, x: Array, t=None, *, key: PRNGKeyArray, **kwargs) -> Array:
        x = jax.vmap(self.encoder)(x).T
        params, static = eqx.partition(self.layers, eqx.is_inexact_array)

        norm_ = lambda norm, z: jax.vmap(norm, in_axes=1, out_axes=1)(z)

        def forward(x, inp):
            p, k = inp
            s4, norm, drop = eqx.combine(p, static)
            z = norm_(norm, x) if self.prenorm else x
            k1, k2 = jax.random.split(k)
            z, _ = s4(z, key=k1)
            z = drop(z, key=k2)

            x = z + x

            if not self.prenorm:
                x = norm_(norm, x)

            return x, None

        x, _ = jax.lax.scan(forward, x, (params, jax.random.split(key, self.n_layers)))

        return x.T

    def setup_step(self) -> Array:
        params, static = eqx.partition(self.layers, eqx.is_array)
        return eqx.filter_vmap(lambda p: eqx.combine(p, static)[0].setup_step())(params)

    def default_state(self) -> Array:
        return jnp.zeros((self.n_layers, self.d_model, self.d_state), jnp.complex64)

    def step(
        self, x: Array, state: Array, caches: tuple[Array, Array]
    ) -> tuple[Array, Array]:
        x = self.encoder(x)
        params, static = eqx.partition(self.layers, eqx.is_inexact_array)

        def block(x, inp):
            p, st, cache = inp
            s4, norm, _ = eqx.combine(
                p, static
            )  # dropout skipped: step is inference-only
            z = norm(x) if self.prenorm else x
            z, st = s4.step(z, st, cache)
            x = z + x
            if not self.prenorm:
                x = norm(x)
            return x, st

        return jax.lax.scan(block, x, (params, state, caches))


class Model(eqx.Module):
    encoder: nn.Linear
    backbone: S4Model
    linear: nn.Linear
    mean: S4
    log_std: S4
    aux: bool = eqx.field(static=True)
    aux_encoder: nn.Linear | None
    aux_linear: nn.Linear | None

    def __init__(
        self,
        d_input: int,
        d_state: int,
        d_output: int,
        L: int,
        d_model: int = 256,
        n_layers: int = 4,
        dropout: float = 0.2,
        aux: bool = False,
        aux_channels: int = 1,
        aux_in: int = 1,
        aux_out: int = 1,
        *,
        key: PRNGKeyArray,
        **kwargs,
    ):
        key, k1, k2, k3, k4, k5 = jax.random.split(key, 6)

        self.encoder = nn.Linear(d_input, d_model, key=k1)
        self.backbone = S4Model(
            d_model, d_state, d_model, n_layers, dropout, L=L, key=k2, **kwargs
        )
        self.linear = nn.Linear(d_model, d_output, key=k3)

        self.mean = S4(d_output, d_state, L=L, transposed=True, key=k4, **kwargs)
        self.log_std = S4(d_output, d_state, L=L, transposed=True, key=k5, **kwargs)
        self.aux = aux
        if aux:
            k1, k2 = jax.random.split(key)
            self.aux_encoder = nn.Linear(aux_channels * aux_in, d_model, key=k1)
            self.aux_linear = nn.Linear(d_model, aux_out, key=k2)
        else:
            self.aux_encoder = None
            self.aux_linear = None

    def __call__(
        self, x: Array, aux: Array | None = None, *, key: PRNGKeyArray
    ) -> tuple[Array, Array, Array | None]:
        k1, k2, k3 = jax.random.split(key, 3)

        x = jax.vmap(self.encoder)(x)

        if aux is not None and self.aux and self.aux_encoder is not None:
            aux = jax.vmap(self.aux_encoder)(aux)
            x = jax.nn.glu(jnp.concatenate([x, aux], -1))

        x = self.backbone(x, key=k1)

        if aux is not None and self.aux and self.aux_linear is not None:
            aux = jax.vmap(self.aux_linear)(x)

        x = jax.vmap(self.linear)(x).T

        mean, _ = self.mean(x, key=k2)
        log_std, _ = self.log_std(x, key=k3)

        return mean.T, jnp.exp(log_std).T, aux

    def setup_step(self) -> tuple[Array, tuple[Array, Array], tuple[Array, Array]]:
        return (
            self.backbone.setup_step(),
            self.mean.setup_step(),
            self.log_std.setup_step(),
        )

    def default_state(self) -> tuple[Array, Array, Array]:
        return (
            self.backbone.default_state(),
            self.mean.default_state(),
            self.log_std.default_state(),
        )

    def step(
        self,
        z: Array,
        state: tuple[Array, Array, Array],
        cache: tuple[
            tuple[Array, Array], tuple[Array, Array, Array], tuple[Array, Array, Array]
        ],
        aux: Array | None = None,
        *,
        key,
    ) -> tuple[
        Array, Array, Array, tuple[Array, Array, Array], Array | None
    ]:  # z: (Z,)
        bs, ms, ls = state
        x = (self.encoder)(z)

        if aux is not None and self.aux and self.aux_encoder is not None:
            aux = (self.aux_encoder)(aux)
            x = jax.nn.glu(jnp.concatenate([x, aux], -1))

        x, bs = self.backbone.step(x, bs, cache[0])

        if aux is not None and self.aux and self.aux_linear is not None:
            aux = (self.aux_linear)(x)

        x = (self.linear)(x)
        mean, ms = self.mean.step(x, ms, cache[1])
        log_std, ls = self.log_std.step(x, ls, cache[2])
        std = jnp.exp(log_std)
        z_next = mean + std * jax.random.normal(key, mean.shape)

        return z_next, mean, std, (bs, ms, ls), aux

import equinox as eqx
import jax
import jax.numpy as jnp
from einops import rearrange, repeat
from jaxtyping import Array, PRNGKeyArray, PyTree
from opt_einsum import contract
from optax import adam, adamw, multi_transform


def _c2r(x: Array) -> Array:
    return jnp.stack([x.real, x.imag], -1)


def _r2c(x: Array) -> Array:
    return jax.lax.complex(x[..., 0], x[..., 1])


def _conj(x: Array) -> Array:
    return jnp.concatenate([x, x.conj()], -1)


def _w_init(w_real: Array, real_type: str, tol: float) -> Array | None:
    w_real = jnp.minimum(w_real, -tol)
    if real_type in ("none", "relu"):
        return -w_real
    elif real_type == "exp":
        return jnp.log(-w_real)
    elif real_type == "sigmoid":
        return jax.scipy.special.logit(-w_real)
    elif real_type == "softplus":
        return jnp.log(jnp.expm1(-w_real))
    else:
        raise NotImplementedError(real_type)


def _w(inv_w_real: Array, w_imag: Array, real_type: str) -> Array:
    if real_type == "none":
        r = -inv_w_real
    elif real_type == "relu":
        r = -jax.nn.relu(inv_w_real)
    elif real_type == "exp":
        r = -jnp.exp(inv_w_real)
    elif real_type == "sigmoid":
        r = -jax.nn.sigmoid(inv_w_real)
    elif real_type == "softplus":
        r = -jax.nn.softplus(inv_w_real)
    else:
        raise NotImplementedError(real_type)
    return r + jnp.imag(1) * w_imag


def cauchy_naive(v: Array, z: Array, w: Array) -> Array:
    v = _conj(v)
    w = _conj(w)
    return jnp.sum(v[..., None] / (z - w[..., None]), -2)


def _linear_params(
    w: Array, P: Array, B: Array, log_dt: Array, broadcast: int, rank: int
) -> dict[str, Array]:
    Q = P.conj()
    B = jnp.tile(B, (1, broadcast, 1))
    P = jnp.tile(P, (1, broadcast, 1))
    Q = jnp.tile(Q, (1, broadcast, 1))
    w = jnp.tile(w, (broadcast, 1))
    dt = jnp.exp(log_dt)
    D = 1.0 / (2.0 / dt[:, None] - w)

    R = jnp.eye(rank) + 2 * jnp.einsum("rhn,hn,shn->hrs", Q, D, P).real
    R = jnp.linalg.solve(R.astype(D.dtype), jnp.moveaxis(Q * D, 0, 1))

    return {
        "D": D,
        "R": jnp.moveaxis(R, 0, 1),
        "P": P,
        "Q": Q,
        "B": B,
        "E": 2.0 / dt[:, None] + w,
    }


def _step_linear(p: dict[str, Array], u: Array, state: Array, N: int) -> Array:
    if state.shape[-1] == N:
        q = p
        cf = lambda a, b, s: jnp.einsum(
            "rhn,rhm,...hm->...hn", _conj(a), _conj(b), _conj(s)[..., :N]
        )
    else:
        q = {k: _conj(v) for k, v in p.items()}
        cf = lambda a, b, s: jnp.einsum("rhn,rhm,...hm->...hn", a, b, s)
    new = q["E"] * state - cf(q["P"], q["Q"], state)
    new = new + 2.0 * q["B"] * u[..., None]
    return q["D"] * (new - cf(q["P"], q["R"], new))


def _descretize(p: dict[str, Array], H: int, N: int) -> tuple[Array, Array]:
    dt_ = p["D"].dtype
    eye = jnp.eye(2 * N, dtype=dt_)[:, None, :]
    dA = _step_linear(p, jnp.zeros(H, dt_), eye, N)
    dA = jnp.transpose(dA, (1, 2, 0))
    dB = _step_linear(p, jnp.ones(H, dt_), jnp.zeros((H, N), dt_), N)

    return dA, _conj(dB)[0]


def _c_tilde(C: Array, dA: Array, L: int) -> Array:
    C_ = _conj(C)
    dA_L = jnp.linalg.matrix_power(dA, L)
    prod = jnp.einsum("hmn,chn->chm", jnp.swapaxes(dA_L, -1, -2), C_)
    return (C_ - prod)[..., :None]


class SSKernelNPLR(eqx.Module):
    C: Array
    log_dt: Array
    B: Array
    P: Array
    w: Array
    inv_w_real: Array | None
    w_imag: Array
    L: int = eqx.field(static=True)
    N: int = eqx.field(static=True)
    H: int = eqx.field(static=True)
    rank: int = eqx.field(static=True)
    broadcast: int = eqx.field(static=True)
    real_type: str = eqx.field(static=True)
    bandlimit: float | None = eqx.field(static=True)

    def __init__(
        self,
        w: Array,
        P: Array,
        B: Array,
        C: Array,
        log_dt: Array,
        L: int,
        real_type: str = "exp",
        real_tol: float = 1e-3,
        bandlimit: int | None = None,
    ) -> None:
        H, N, rank = log_dt.shape[-1], w.shape[-1], P.shape[-3]

        assert H % w.shape[0] == 0

        broadcast = H // w.shape[0]

        C = jnp.broadcast_to(C, jnp.broadcast_shapes(C.shape, (1, H, N)))
        B = B[None]
        inv_w_real = _w_init(w.real, real_type, real_tol)

        wc = _w(inv_w_real, w.imag, real_type)  # ty: ignore[invalid-argument-type]

        dA, _ = _descretize(_linear_params(wc, P, B, log_dt, broadcast, rank), H, N)
        C = _c_tilde(C, dA, L)
        self.C = _c2r(C)
        self.B = _c2r(B)
        self.P = _c2r(P)
        self.log_dt = log_dt
        self.inv_w_real = inv_w_real
        self.w_imag = w.imag

        self.w = _w(self.inv_w_real, self.w_imag, self.real_type)  # ty: ignore[invalid-argument-type]

        self.L = L
        self.N = N
        self.H = H
        self.rank = rank
        self.broadcast = broadcast
        self.real_type = real_type
        self.bandlimit = bandlimit

    def __call__(
        self, state: Array | None = None, rate: float = 1.0, L: int | None = None
    ) -> tuple[Array, Array | None]:
        if L is None:
            L = round(self.L / rate)
        assert round(rate * L) <= self.L, "need a longer kernel: build with a larger L"

        descrete_L = round(self.L / rate)

        dt = jnp.exp(self.log_dt) * rate

        B = _r2c(self.B)
        C = _r2c(self.C)
        P = _r2c(self.P)

        Q = P.conj()

        # w = _w(self.inv_w_real, self.w_imag, self.real_type)

        omega = jnp.exp(
            jnp.imag(2) * jnp.pi * jnp.arange(descrete_L // 2 + 1) / descrete_L
        ).astype(self.w.dtype)

        z = 2 * (1 - omega) / (1 + omega)

        B = jnp.tile(B, (1, self.broadcast, 1))
        P = jnp.tile(P, (1, self.broadcast, 1))
        Q = jnp.tile(Q, (1, self.broadcast, 1))
        w = jnp.tile(self.w, (self.broadcast, 1))

        if self.bandlimit is not None:
            freqs = dt[:None] / rate * (jnp.abs(w.imag) / (2 * jnp.pi))
            C = C * (freqs < self.bandlimit * 0.5)

        if state is not None:
            s = _conj(state) if state.shape[-1] == self.N else state

            sA = s * _conj(w) - jnp.einsum("bhm,rhm,rhn->bhn", s, _conj(Q), _conj(P))
            s = (s / dt[:, None] + sA / 2)[..., : self.B]
            B = jnp.concatenate([s, B], -3)

        w = w * dt[:, None]
        B = jnp.concatenate([B, P], -3)
        C = jnp.concatenate([C, Q], -3)
        v = B[:, None] * C[None]

        r = cauchy_naive(v, z, w) * dt[None, None, :, None]

        if self.rank == 1:
            k_f = r[:-1, :-1] - r[:-1, -1:] * r[-1:, :-1] / (1 + r[-1:, -1:])
        else:
            r00, r01, r10 = (
                r[: -self.rank, : -self.rank],
                r[: -self.rank, -self.rank :],
                r[-self.rank :, : -self.rank],
            )
            r11 = jnp.moveaxis(
                r[-self.rank :, -self.rank :], (0, 1), (-2, -1)
            )  # (H, Lf, self.rank, self.rank)
            r11 = jnp.linalg.inv(jnp.eye(self.rank) + r11)
            r11 = jnp.moveaxis(r11, (-2, -1), (0, 1))
            k_f = r00 - jnp.einsum("ijhn,jkhn,klhn->ilhn", r01, r11, r10)

        k_f = k_f * 2 / (1 + omega)

        k = jnp.fft.ifft(k_f, n=descrete_L)[..., : self.L]
        k_state = k[:-1] if state is not None else None
        return k[-1], k_state

    def setup_step(self) -> tuple[Array, Array]:
        p = _linear_params(
            self.w, _r2c(self.P), _r2c(self.B), self.log_dt, self.broadcast, self.rank
        )

        return _descretize(p, self.H, self.N)


def step(
    dA: Array, dB: Array, dC: Array, u: Array, state: Array
) -> tuple[Array, Array]:
    new = jnp.einsum("hmn,...hn->...hm", dA, state) + dB * u[..., None]
    return jnp.einsum("chn,...hn->...ch", dC, new).real, new


SSM = {"log_dt", "B", "P", "inv_w_real", "w_imag"}


def labels(params: PyTree):
    def f(path: PyTree, _):
        name = getattr(path[-1], "name", None)
        return "ssm" if name in SSM else "regular"

    return jax.tree_util.tree_flatten_with_path(f, params)


optim = lambda lr, wd: multi_transform(
    {"ssm": adam(1e-3), "regular": adamw(lr, weight_decay=wd)}, labels
)


def transition(measure: str, N: int) -> tuple[Array, Array]:
    """A, B transition matrices for different measures"""
    # Legendre (translated)
    if measure == "legt":
        Q = jnp.arange(N, dtype=jnp.float64)
        R = (2 * Q + 1) ** 0.5
        j, i = jnp.meshgrid(Q, Q)
        A = R[:, None] * jnp.where(i < j, (-1.0) ** (i - j), 1) * R[None, :]
        B = R[:, None]
        A = -A

        # Halve again for timescale correctness
        A *= 0.5
        B *= 0.5
    # Legendre (scaled)
    elif measure == "legs":
        q = jnp.arange(N, dtype=jnp.float64)
        col, row = jnp.meshgrid(q, q)
        r = 2 * q + 1
        M = -(jnp.where(row >= col, r, 0) - jnp.diag(q))
        T = jnp.sqrt(jnp.diag(2 * q + 1))
        A = T @ M @ jnp.linalg.inv(T)
        B = jnp.diag(T)[:, None]
    elif measure == "legsd":
        # Essentially equivalent to S4D-LegS
        q = jnp.arange(N, dtype=jnp.float64)
        col, row = jnp.meshgrid(q, q)
        r = 2 * q + 1
        M = -(jnp.where(row >= col, r, 0) - jnp.diag(q))
        T = jnp.sqrt(jnp.diag(2 * q + 1))
        A = T @ M @ jnp.linalg.inv(T)
        B = jnp.diag(T)[:, None]
        A += 0.5 * B * B[None, :, 0]
        B = B / 2.0
    elif measure in ["fourier_diag", "foud"]:
        # Essentially equivalent to S4D-Lin
        freqs = jnp.arange(N // 2)
        d = jnp.stack([freqs, jnp.zeros(N // 2)], axis=-1).reshape(-1)[:-1]
        A = 2 * jnp.pi * (-jnp.diag(d, 1) + jnp.diag(d, -1))
        A = A - 0.5 * jnp.eye(N)
        B = jnp.zeros(N)
        B[0::2] = 2**0.5
        B[0] = 1
        B = B[:, None]
    elif measure in ["fourier", "fout"]:
        freqs = jnp.arange(N // 2)
        d = jnp.stack([jnp.zeros(N // 2), freqs], axis=-1).reshape(-1)[1:]
        A = jnp.pi * (-jnp.diag(d, 1) + jnp.diag(d, -1))
        B = jnp.zeros(N)
        B[0::2] = 2**0.5
        B[0] = 1

        # Subtract off rank correction - this corresponds to the other endpoint u(t-1) in this case
        A = A - B[:, None] * B[None, :]
        B = B[:, None]
    else:
        raise NotImplementedError

    return A, B


def rank_corection(measure: str, N: int, rank: int = 1) -> Array:
    if measure == "legs":
        assert rank >= 1
        P = jnp.expand_dims(jnp.sqrt(0.5 + jnp.arange(N)), 0)
    elif measure == "legt":
        assert rank >= 2
        P = jnp.sqrt(1 + 2 * jnp.arange(N))
        P0 = P
        P0 = P0.at[0::2].set(0.0)
        P1 = P
        P1 = P1.at[1::2].set(0.0)
        P = jnp.stack((P0, P1), 0)
        P *= 2 ** (-0.5)
    elif measure in ["fourier", "fout"]:
        P = jnp.zeros(N)
        P = P.at[0::2].set(2**0.5)
        P = jnp.expand_dims(P.at[0].set(1.0), 0)
    elif measure in ["fourier_diag", "foud", "legsd"]:
        P = jnp.zeros((1, N))
    d = P.shape[0]
    if rank > d:
        P = jnp.concatenate((P, jnp.zeros((rank - d, N))), 0)
    return P


def nplr(
    measure: str, N: int, rank: int, diagonilize_precision=True
) -> tuple[Array, Array, Array, Array]:
    A, B = transition(measure, N)
    P = rank_corection(measure, N, rank)
    AP = A + jnp.sum(jnp.expand_dims(P, -2) * jnp.expand_dims(P, -1), -3)

    _A = AP + AP.transpose(-1, -2)

    w_re = jnp.mean(jnp.diag(AP), -1, keepdims=True)

    w_im, V = jnp.linalg.eigh(AP * jnp.imag(-1))

    w: Array = w_re + jnp.imag(1) * w_im

    _, idx = jnp.sort(w.imag)

    w_sorted = w[idx]
    V_sorted: Array = V[:, idx]
    V = V_sorted[:, : N // 2]
    w = w_sorted[: N // 2]
    if jnp.abs(w[-1]) > 1e-4:
        V = V.at[:, -1].set(0)
        V = V.at[0, -1].set(2**-0.5)
        V = V.at[1, -1].set(2**-0.5 * jnp.imag(1))
    _AP = (V * w[..., None, :]) @ jnp.swapaxes(V.conj(), -1, -2)
    V_inv = V.conj().transpose(-1, -2)

    B = contract("ij, j -> i", V_inv, B)
    P = contract("ij, ...j -> ...i", V_inv, P)

    return w, P, B, V


def ssm(measure: str, N: int, R: int, H: int, **ssm_args):
    """Dispatcher to create single SSM initialization

    N: state size
    R: rank (for DPLR parameterization)
    H: number of independent SSM copies
    """

    w, P, B, V = nplr(measure, N, R, **ssm_args)
    w = repeat(w, "n -> s n", s=H)
    P = repeat(P, "r n -> r s n", s=H)
    B = repeat(B, "n -> s n", s=H)
    V = repeat(V, "n m -> s n m", s=H)
    return w, P, B, V


combinations = {
    "hippo": ["legs", "fourier"],
    "diag": ["diag-inv", "diag-lin"],
    "all": ["legs", "fourier", "diag-inv", "diag-lin"],
}


def combination(
    measures: str, N: int, R: int, S: int, **ssm_args
) -> tuple[Array, Array, Array, Array]:
    measures_l = combinations.get(measures, [measures])
    w, P, B, V = zip(
        *[ssm(measure, N, R, S // len(measures), **ssm_args) for measure in measures_l]
    )

    return (
        jnp.concatenate(w, 0),
        jnp.concatenate(P, 0),
        jnp.concatenate(B, 0),
        jnp.concatenate(V, 0),
    )


def power(L: int, A: Array, v: Array | None = None) -> tuple[Array, Array | None]:
    I = jnp.eye(A.shape[-1])

    powers = [A]
    l = 1

    def f(carry):
        l, p, i, l1 = carry
        if l % 2 == 1:
            i = p[-1] @ i
        l //= 2
        l1 *= 2
        p.append(p[-1] @ p[-1])
        return l, p, i, l1

    L, powers, I, l = jax.lax.while_loop(lambda c: c[0] == 0, f, (L, powers, I, l))

    if v is None:
        return I, None

    k = v.shape[-1] - l

    v_ = powers.pop() @ v[..., l:]
    v = v[..., :l]
    v = v.at[..., :k].add(v_)

    def f1(carry):
        V, p = carry
        V = rearrange(v, "... (z l) -> ... z l", z=2)
        V = V[..., 0, :] + p.pop() @ V[..., 1, :]
        return (V, p)

    v, _ = jax.lax.while_loop(lambda c: c[0].shape[-1] > 1, f1, (v, powers))

    return I, v.squeeze(-1)


class SSKernel(eqx.Module):
    kernel: SSKernelNPLR
    N: int = eqx.field(static=True)
    H: int = eqx.field(static=True)
    channels: int = eqx.field(static=True)
    n_ssm: int = eqx.field(static=True)

    def __init__(
        self,
        H: int,
        N: int = 64,
        L: int | None = None,
        measure: str = "legs",
        rank: int = 1,
        channels: int = 1,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        deterministic: bool = False,
        n_ssm: int | None = None,
        *,
        key: PRNGKeyArray,
        **kwargs,
    ):
        self.N = N
        self.H = H
        self.channels = channels
        self.n_ssm = n_ssm if n_ssm is not None else H

        w, P, B, V = combination(measure, self.N, rank, self.n_ssm, **kwargs)

        if deterministic:
            log_dt = jnp.exp(jnp.linspace(jnp.log(dt_min), jnp.log(dt_max), H))
            C = jnp.zeros((channels, H, rank, self.n_ssm), dtype=jnp.float32)
            C[:, :, :1] = 1.0
            C = contract("hmn, chn -> chm", V.conj().transpose(-1, -2), C)
        else:
            log_dt = jax.random.normal(key, (self.H,)) * (
                jnp.log(dt_max) - jnp.log(dt_min)
            ) + jnp.log(dt_min)

        B = repeat(B, "t n -> (v t) n", v=self.n_ssm // B.shape[-2])
        P = repeat(P, "r t n -> r (v t) n", v=self.n_ssm // P.shape[-2])
        w = repeat(w, "t n -> (v t) n", v=self.n_ssm // w.shape[-2])

        self.kernel = SSKernelNPLR(
            w,
            P,
            B,
            C,
            log_dt,
            L=L,  # ty: ignore[invalid-argument-type]
        )

    def __call__(
        self, state: Array | None = None, L: int | None = None, rate: int | None = None
    ) -> tuple[Array, Array | None]:
        return self.kernel(state=state, L=L, rate=rate)  # ty: ignore[invalid-argument-type]

    def forward_state(self, u: Array, state: Array) -> Array:
        (
            dA,
            dB,
        ) = self.kernel.setup_step()

        conj = state.shape[-1] != dA.shape[-1]

        if conj:
            state = _conj(state)

        def f(s, u_t):
            return jnp.einsum("hmn,hn->hm", dA, s) + dB * u_t[:, None], None

        s, _ = jax.lax.scan(f, state.astype(dA.dtype), u.T)
        return s[..., : s.shape[-1] // 2] if conj else s

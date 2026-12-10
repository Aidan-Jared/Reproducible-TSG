import equinox as eqx
import jax
import jax.numpy as jnp
from equinox import nn
from jax.numpy import fft
from jax.scipy.stats import norm
from jaxtyping import Array, PRNGKeyArray, PyTree


class SpectralFilter(eqx.Module):
    in_size: int = eqx.field(static=True)
    out_size: int = eqx.field(static=True)
    sig_net: nn.MLP
    mu_net: nn.MLP
    inference: bool

    def __init__(
        self,
        d: int,
        in_size: int,
        FFT: int,
        hidden: int,
        flip: bool = False,
        *,
        key: PRNGKeyArray,
    ):
        if FFT:
            out_size = d - in_size + 1
        else:
            out_size = d - in_size
        if flip:
            in_size, out_size = out_size, in_size
        self.out_size = out_size
        self.in_size = in_size

        k1, k2 = jax.random.split(key)

        self.sig_net = nn.MLP(
            in_size,
            out_size,
            width_size=hidden,
            depth=2,
            activation=jax.nn.sigmoid,
            key=k1,
        )
        self.mu_net = nn.MLP(
            in_size,
            out_size,
            width_size=hidden,
            depth=2,
            activation=jax.nn.sigmoid,
            key=k2,
        )

        self.inference = False

    def _split(self, x: Array, flip: bool) -> tuple[Array, Array]:
        a, b = x[: self.in_size], x[self.in_size :]
        return (b, a) if flip else (a, b)

    def _join(self, a: Array, b: Array, flip: bool) -> Array:
        return jnp.concatenate([b, a] if flip else [a, b])

    def __call__(self, x: Array, flip: bool = False) -> tuple[Array, Array, Array]:

        x1, x2 = self._split(x, flip)

        sig = self.sig_net(x1)
        mu = self.mu_net(x1)

        z = self._join(x1, x2 * jnp.exp(sig) + mu, flip)

        return z, norm.logpdf(z).sum(), sig.sum()

    def inverse(self, z: Array, flip: bool = False) -> Array:
        z1, z2 = self._split(z, flip)
        sig = self.sig_net(z1)
        mu = self.mu_net(z1)

        return self._join(z1, (z2 - mu) * jnp.exp(-sig), flip)


class AttentionNet(eqx.Module):
    cell: nn.LSTMCell
    rnn_out: nn.Linear
    net: nn.MLP

    def __init__(self, in_size: int, hidden: int, out_size: int, *, key: PRNGKeyArray):
        ks = jax.random.split(key, 3)
        self.cell = nn.LSTMCell(input_size=1, hidden_size=20, key=ks[0])
        self.rnn = nn.Linear(in_features=20, out_features=1, key=ks[1])

        self.net = nn.MLP(
            in_size,
            out_size,
            width_size=hidden,
            depth=2,
            activation=jax.nn.sigmoid,
            key=ks[2],
        )

    def __call__(self, x: Array):
        def f(carry, x_t):
            h, c = self.cell(x_t, carry)
            return (h, c), h

        init = (jnp.zeros(self.cell.hidden_size), jnp.zeros(self.cell.hidden_size))

        _, hs = jax.lax.scan(f, init, x[:, None])

        return self.net(hs)


class AttentionFilter(eqx.Module):
    in_size: int = eqx.field(static=True)
    out_size: int = eqx.field(static=True)
    sig_net: AttentionNet
    mu_net: AttentionNet

    def __init__(
        self,
        d: int,
        in_size: int,
        FFT: int,
        hidden: int,
        flip: bool = False,
        *,
        key: PRNGKeyArray,
    ):
        if FFT:
            out_size = d - in_size + 1
            pz_size = d + 1
        else:
            out_size = d - in_size
            pz_size = d
        if flip:
            in_size, out_size = out_size, in_size
        self.out_size = out_size
        self.in_size = in_size

        k1, k2 = jax.random.split(key)

        self.sig_net = AttentionNet(in_size, hidden, out_size, key=k1)
        self.mu_net = AttentionNet(in_size, hidden, out_size, key=k2)

    def ___call__(self, x: Array, flip: bool = False):
        x1 = x[: self.in_size]
        x2 = x[self.in_size :]

        if flip:
            x2, x1 = x1, x2

        sig = self.sig_net(x).reshape(-1, self.out_size)

        mu = self.mu_net(x).reshape(-1, self.out_size)
        z1 = x1
        z2 = x2 * jnp.exp(sig) + mu
        if flip:
            z2, z1 = z1, z2

        z_hat = jnp.concatenate([z1, z2], -1)

        return z_hat, log_pz, jnp.sum(sig, -1)


class DFT(eqx.Module):
    n_fft: int = eqx.field(static=True)

    def __init__(self, n_fft: int = 100):
        self.n_fft = n_fft

    def __call__(self, x: Array) -> Array:
        t = fft.fftshift(fft.fft(x))[: self.n_fft // 2 + 1] / self.n_fft
        return jnp.concatenate([t.real, t.imag])

    def inverse(self, x: Array) -> Array:
        re, im = jnp.split(x, 2)

        re = jnp.concatenate([re, jnp.flip(re)[1:]])
        im = jnp.concatenate([im, -jnp.flip(im)[1:]])

        return self.n_fft * fft.ifft(fft.ifftshift(re + 1j * im)).real


class FourierFlow(eqx.Module):
    bijectors: PyTree[SpectralFilter]
    transform: DFT
    norm: bool = eqx.field(static=True)
    fft_size: int = eqx.field(static=True)
    FFT: bool = eqx.field(static=True)
    flips: list[bool] = eqx.field(static=True)
    dim: int = eqx.field(static=True)
    inference: bool
    mu: Array = eqx.field(static=True)
    sig: Array = eqx.field(static=True)

    def __init__(
        self,
        hidden: int,
        in_size: int,
        fft_size: int,
        n_flows: int,
        FFT: bool = True,
        flip=True,
        *,
        key: PRNGKeyArray,
    ):
        self.fft_size = fft_size

        self.flips = [flip and bool(i % 2) for i in range(n_flows)]
        keys = jax.random.split(key, n_flows)

        layers = lambda ky, i: SpectralFilter(
            fft_size, in_size, FFT, hidden=hidden, flip=self.flips[i], key=ky
        )

        self.bijectors = eqx.filter_vmap(layers)(keys, jnp.arange(n_flows))

        self.transform = DFT(fft_size)
        self.FFT = FFT
        self.inference = False
        self.dim = fft_size + int(FFT)
        self.mu = jnp.zeros(self.dim)
        self.sig = jnp.ones(self.dim)

    def inverse(self, x: Array) -> Array:
        params, static = eqx.partition(self.bijectors, eqx.is_inexact_array)

        def f(x: Array, it: tuple[SpectralFilter, list[bool]]):
            p, f = it
            layer: SpectralFilter = eqx.combine(p, static)
            x = layer.inverse(x, flip=f[0])

            return x, None

        x, _ = jax.lax.scan(f, x, (params, self.flips), reverse=True)

        x = x * self.sig + self.mu

        return self.transform.inverse(x) if self.FFT else x

    def noise(self, key: PRNGKeyArray, n: int) -> Array:
        """
        Samples a batch of standard normal latent vectors.

        Args:
            key: JAX PRNG key for random sampling.
            n: Batch size (number of latent vectors to sample).

        Returns:
            Gaussian noise array of shape `(n, latent_dim)`.
        """
        return jax.random.normal(key, (n, self.dim))

    def __call__(
        self,
        x: Array,
        *,
        inference: bool | None = None,
        key: PRNGKeyArray | None = None,
    ) -> tuple[Array, Array, Array] | Array | None:
        if inference is None:
            inference = self.inference

        if not inference:
            params, static = eqx.partition(self.bijectors, eqx.is_inexact_array)

            def f(carry: tuple[Array, Array], it: tuple[PyTree, list[bool]]):
                x, _ = carry
                p, f = it
                layer: SpectralFilter = eqx.combine(p, static)
                x, log_pz, lj = layer(x, flip=f[0])

                return (x, log_pz), lj

            if self.FFT:
                x = (x - self.mu) / self.sig
                x = jax.lax.stop_gradient(self.transform(x))

            (x, log_pz), log_jacobs = jax.lax.scan(
                f, (x, jnp.zeros_like(x)), (params, self.flips)
            )

            return x, log_pz, log_jacobs.sum()

        elif inference and key is not None:
            return self.inverse(x)


def fit_normalizer(model: FourierFlow, X_train: Array) -> FourierFlow:
    S = jax.vmap(model.transform)(X_train)
    mean = S.mean(0)
    std = S.std(0, ddof=1)
    std = jnp.where(std < 1e-8, 1.0, std)
    return eqx.tree_at(lambda m: (m.mean, m.std), model, (mean, std))

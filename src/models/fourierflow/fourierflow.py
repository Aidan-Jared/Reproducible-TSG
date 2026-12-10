import enum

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
            in_size = out_size = d - in_size + 1
        else:
            in_size = out_size = d - in_size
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

        sig = jax.vmap(self.sig_net, in_axes=1, out_axes=1)(x1)
        mu = jax.vmap(self.mu_net, in_axes=1, out_axes=1)(x1)

        z = self._join(x1, x2 * jnp.exp(sig) + mu, flip)

        return z, norm.logpdf(z).sum(), sig.sum()

    def inverse(self, z: Array, flip: bool = False) -> Array:
        z1, z2 = self._split(z, flip)
        sig = jax.vmap(self.sig_net, in_axes=1, out_axes=1)(z1)
        mu = jax.vmap(self.mu_net, in_axes=1, out_axes=1)(z1)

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
            in_size = out_size = d - in_size + 1
        else:
            in_size = out_size = d - in_size
        if flip:
            in_size, out_size = out_size, in_size
        self.out_size = out_size
        self.in_size = in_size

        k1, k2 = jax.random.split(key)

        self.sig_net = AttentionNet(in_size, hidden, out_size, key=k1)
        self.mu_net = AttentionNet(in_size, hidden, out_size, key=k2)

    def _split(self, x: Array, flip: bool) -> tuple[Array, Array]:
        a, b = x[: self.in_size], x[self.in_size :]
        return (b, a) if flip else (a, b)

    def _join(self, a: Array, b: Array, flip: bool) -> Array:
        return jnp.concatenate([b, a] if flip else [a, b])

    def ___call__(self, x: Array, flip: bool = False):
        x1, x2 = self._split(x, flip)

        sig = jax.vmap(self.sig_net, in_axes=1, out_axes=1)(x1)
        mu = jax.vmap(self.mu_net, in_axes=1, out_axes=1)(x1)

        z = self._join(x1, x2 * jnp.exp(sig) + mu, flip)

        return z, norm.logpdf(z).sum(), sig.sum()


class DFT(eqx.Module):
    n_fft: int = eqx.field(static=True)

    def __call__(self, x: Array) -> Array:
        t = fft.fftshift(fft.fft(x, axis=0), axes=0)[: self.n_fft // 2 + 1] / self.n_fft
        return jnp.concatenate([t.real, t.imag], axis=0)

    def inverse(self, z: Array) -> Array:
        re, im = jnp.split(z, 2, axis=0)
        half = jnp.conj(jnp.flip(re + 1j * im, axis=0))
        return self.n_fft * fft.irfft(half, n=self.n_fft, axis=0)


class FourierFlow(eqx.Module):
    bijectors: PyTree[SpectralFilter | AttentionFilter]
    transform: DFT | None
    fft_size: int = eqx.field(static=True)
    FFT: bool = eqx.field(static=True)
    flips: list[bool] = eqx.field(static=True)
    dim: int = eqx.field(static=True)
    channels: int = eqx.field(static=True)
    inference: bool
    mu: Array
    sig: Array

    def __init__(
        self,
        hidden: int,
        in_size: int,
        channels: int,
        fft_size: int,
        n_flows: int,
        FFT: bool = True,
        layer: str = "spectral",
        flip=True,
        *,
        key: PRNGKeyArray,
    ):
        self.fft_size = fft_size

        self.flips = [flip and bool(i % 2) for i in range(n_flows)]
        keys = jax.random.split(key, n_flows)

        if layer == "spectral":
            self.bijectors = [
                SpectralFilter(
                    fft_size, in_size, FFT, hidden=hidden, flip=self.flips[i], key=ky
                )
                for i, ky in enumerate(keys)
            ]

        elif layer == "attention":
            self.bijectors = [
                AttentionFilter(
                    fft_size, in_size, FFT, hidden=hidden, flip=self.flips[i], key=ky
                )
                for i, ky in enumerate(keys)
            ]

        self.transform = DFT(fft_size) if FFT else None
        self.FFT = FFT
        self.inference = False
        self.dim = fft_size + (int(FFT) * 2)
        self.mu = jnp.zeros((fft_size, channels))
        self.sig = jnp.ones((fft_size, channels))
        self.channels = channels

    def inverse(self, x: Array) -> Array:

        for f, layer in zip(reversed(self.flips), reversed(self.bijectors)):
            x = layer.inverse(x, flip=f)
        return (
            self.transform.inverse(x * self.sig + self.mu)
            if self.FFT and self.transform is not None
            else x
        )

    def noise(self, key: PRNGKeyArray, n: int) -> Array:
        """
        Samples a batch of standard normal latent vectors.

        Args:
            key: JAX PRNG key for random sampling.
            n: Batch size (number of latent vectors to sample).

        Returns:
            Gaussian noise array of shape `(n, latent_dim)`.
        """
        return jax.random.normal(key, (n, self.dim, self.channels))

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
            if self.FFT and self.transform is not None:
                x = jax.lax.stop_gradient(self.transform(x))

                x = (x - self.mu) / self.sig

            log_jacobs = jnp.zeros(1)
            for i, layer in enumerate(self.bijectors):
                x, log_pz, lj = layer(x, flip=self.flips[i])
                log_jacobs += lj

            return x, log_pz, log_jacobs

        elif inference and key is not None:
            return self.inverse(x)


def fit_normalizer(model: FourierFlow, X_train: Array) -> FourierFlow:
    if model.transform is not None:
        S = jax.vmap(model.transform)(X_train)
        mean = S.mean(0)
        std = S.std(0, ddof=1)
        std = jnp.where(std < 1e-8, 1.0, std)
        model = eqx.tree_at(
            lambda m: (m.mu, m.sig),
            model,
            (jax.lax.stop_gradient(mean), jax.lax.stop_gradient(std)),
        )
    return model

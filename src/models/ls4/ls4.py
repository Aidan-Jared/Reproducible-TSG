import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from .s4 import Model, act


class Decoder(eqx.Module):
    latent: Model
    decoder: Model
    z_prior: Array
    x_prior: Array
    activation: str = eqx.field(static=True)

    def __init__(
        self,
        z_dim: int,
        in_channels: int,
        activation: str,
        L: int,
        *,
        key: PRNGKeyArray,
        **kwargs,
    ):
        k1, k2 = jax.random.split(key)
        self.latent = Model(
            d_input=z_dim, d_output=z_dim, L=L, **kwargs["prior"], key=k1
        )
        self.decoder = Model(
            d_input=z_dim, d_output=in_channels, L=L, **kwargs["decoder"], key=k2
        )

        self.activation = activation
        self.z_prior = jnp.zeros(z_dim, dtype=jnp.float32)
        self.x_prior = jnp.zeros(in_channels, dtype=jnp.float32)

    def sample(self, seq_len: int, *, key: PRNGKeyArray) -> Array:
        zs = self.z_prior
        hidden_state_z = self.latent.default_state()
        cache = self.latent.setup_step()

        key, lk = jax.random.split(key)

        def l_f(
            carry: tuple[
                Array,
                tuple[Array, Array, Array],
            ],
            k: PRNGKeyArray,
        ):
            z_t, h_z = carry
            z_t, _, _, h_z, _ = self.latent.step(z_t, h_z, cache, key=k)
            return (z_t, h_z), z_t

        _, zs = jax.lax.scan(l_f, (zs, hidden_state_z), jax.random.split(lk, seq_len))

        if not self.decoder.aux:
            x, _, _ = self.decoder(zs, None, key=key)
        else:
            xs = self.x_prior

            hidden_state_x = self.decoder.default_state()

            cache = self.decoder.setup_step()

            def d_f(
                carry: tuple[Array, tuple[Array, Array, Array], Array, int],
                k: PRNGKeyArray,
            ):
                x_t, h_x, z, t = carry
                _, x_t, _, h_x, _ = self.decoder.step(z[t], h_x, cache, aux=x_t, key=k)
                return (x_t, h_x, z, t + 1), x_t

            _, x = jax.lax.scan(
                d_f, (xs, hidden_state_x, zs, 0), jax.random.split(key, seq_len)
            )

        return act(x, self.activation)

    def __call__(
        self, x: Array, z: Array, aux: Array | None = None, *, key: PRNGKeyArray
    ) -> tuple[Array, Array, Array, Array]:
        z_input = jnp.vstack([self.z_prior, z[:-1]])
        x_input = jnp.vstack([self.x_prior, x[:-1]])

        prior_mean, prior_std, _ = self.latent(z_input, x_input, key=key)
        dec_mean, dec_std, _ = self.decoder(z_input, x_input, key=key)

        return dec_mean, dec_std, prior_mean, prior_std


class Encoder(eqx.Module):
    latent: Model

    def __init__(self, in_channels: int, z_dim: int, *, key: PRNGKeyArray, **kwargs):
        self.latent = Model(
            d_input=in_channels,
            d_output=z_dim,
            L=in_channels,
            **kwargs["posterior"],
            key=key,
        )

    def __call__(self, x: Array, *, key: PRNGKeyArray) -> tuple[Array, Array, Array]:
        k1, k2 = jax.random.split(key)
        post_mean, post_std, _ = self.latent(x, key=k1)

        eps = jax.random.normal(k2, post_std.shape, dtype=jnp.float32)

        return (eps * post_std) + post_mean, post_mean, post_std


class LS4(eqx.Module):
    encoder: Encoder
    decoder: Decoder
    inference: bool
    L: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        z_dim: int,
        L: int,
        *,
        key: PRNGKeyArray,
        **kwargs,
    ):
        k1, k2 = jax.random.split(key)
        self.encoder = Encoder(
            in_channels=in_channels,
            z_dim=z_dim,
            L=L,
            **kwargs["encoder"],
            key=k1,
        )
        self.decoder = Decoder(
            in_channels=in_channels,
            z_dim=z_dim,
            L=L,
            **kwargs["decoder"],
            key=k2,
        )
        self.inference = False
        self.L = L

    def __call__(
        self, x: Array, *, key: PRNGKeyArray, inference: bool | None = None
    ) -> tuple[Array, Array, Array, Array, Array, Array] | Array:
        if inference is None:
            inference = self.inference
        if not inference:
            k1, k2 = jax.random.split(key)

            z_post, z_post_mean, z_post_std = self.encoder(x, key=k1)

            dec_mean, dec_std, z_prior_mean, z_prior_std = self.decoder(
                x, z_post, key=k2
            )

            return z_post_mean, z_post_std, dec_mean, dec_std, z_prior_mean, z_prior_std

        else:
            x = self.decoder.sample(x.shape[0], key=key)
            return x

    def noise(self, key: PRNGKeyArray, n: int) -> Array:
        return jax.vmap(lambda n: jnp.arange(self.L), out_axes=0)(jnp.arange(n))

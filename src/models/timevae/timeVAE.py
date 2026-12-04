"""JAX/Equinox implementation of TimeVAE (Variational Autoencoder for Time-Series Generation).

Based on the paper:
    Abhyuday Desai, Cynthia Freeman, Zuhui Wang, and Ian Beaver,
    "TimeVAE: A Variational Auto-Encoder for Multivariate Time Series Generation,"
    arXiv:2111.08095, 2021.
    arXiv: https://arxiv.org/abs/2111.08095

Adapted from the official TensorFlow/Keras implementation:
    https://github.com/abudesai/timeVAE
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox import nn
from jaxtyping import Array, PRNGKeyArray


def sampling(z_mean: Array, z_log_var: Array, *, key: PRNGKeyArray) -> Array:
    """Applies the VAE reparameterization trick to sample a latent vector.

    Computes $z = \\mu + \\exp(0.5 \\cdot \\log \\sigma^2) \\odot \\epsilon$, where
    $\\epsilon \\sim \\mathcal{N}(0, I)$.

    Args:
        z_mean: Posterior mean vector of shape `(latent_dim,)`.
        z_log_var: Posterior log-variance vector of shape `(latent_dim,)`.
        key: JAX PRNG key for sampling standard normal noise.

    Returns:
        Sampled latent vector `z` of shape `(latent_dim,)`.
    """
    eps = jax.random.normal(key, shape=(z_mean.shape[0],))
    return z_mean + jnp.exp(0.5 * z_log_var) * eps


class EncoderDense(eqx.Module):
    """Fully-connected MLP encoder for TimeVAE.

    Flattens the multivariate time series and passes it through a stack of ReLU-activated
    linear layers to parameterize the Gaussian posterior distribution.

    Attributes:
        block: Sequential list of hidden linear layers.
        fc1: Linear projection outputting posterior means (`z_mean`).
        fc2: Linear projection outputting posterior log-variances (`z_log_var`).
        inference: Default flag controlling whether sampling is bypassed.
    """

    block: list[nn.Linear]
    fc1: nn.Linear
    fc2: nn.Linear
    inference: bool

    def __init__(
        self,
        in_channels: int,
        hidden_sizes: list | None,
        latent_dim: int,
        feat_dim: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Initializes the EncoderDense module.

        Args:
            in_channels: Temporal sequence length (`seq_len`) of the input time series.
            hidden_sizes: List of hidden layer widths. Defaults to `[50, 100, 200]`.
            latent_dim: Dimensionality of the latent space.
            feat_dim: Number of features/channels per time step.
            key: JAX PRNG key for initializing linear layers.
        """
        self.inference = False
        if hidden_sizes is None:
            hidden_sizes = [50, 100, 200]
        keys = jax.random.split(key, len(hidden_sizes) + 2)
        chans = [in_channels * feat_dim] + hidden_sizes
        self.block = [
            nn.Linear(chans[i], chans[i + 1], key=keys[i])
            for i in range(len(hidden_sizes))
        ]

        self.fc1 = nn.Linear(hidden_sizes[-1], latent_dim, key=keys[-2])
        self.fc2 = nn.Linear(hidden_sizes[-1], latent_dim, key=keys[-1])

    def __call__(
        self, x: Array, *, key: PRNGKeyArray, inference: None | bool = None
    ) -> tuple[Array, Array, Array] | Array:
        """Encodes a single time series into posterior latent parameters or mean.

        Args:
            x: Input time series array of shape `(seq_len, feat_dim)`.
            key: JAX PRNG key for reparameterized latent sampling.
            inference: Optional override for `self.inference`. If `True`, returns only `z_mean`.

        Returns:
            If `inference` is `True`, returns `z_mean` of shape `(latent_dim,)`.
            Otherwise, returns `(z_mean, z_log_var, z)` where each element has shape `(latent_dim,)`.
        """
        x = jnp.ravel(x)

        for layer in self.block:
            x = jax.nn.relu(layer(x))
        z_mean = self.fc1(x)

        if inference is None:
            inference = self.inference
        if inference:
            return z_mean
        z_log_var = self.fc2(x)

        return z_mean, z_log_var, sampling(z_mean, z_log_var, key=key)


class DecoderDense(eqx.Module):
    """Fully-connected MLP decoder for TimeVAE.

    Maps a latent vector back to a reconstructed multivariate time series via reversed
    hidden linear layers and reshaping.

    Attributes:
        blocks: Sequential list of hidden linear layers.
        fc1: Output linear layer projecting to `seq_len * feat_dim`.
        t: Target temporal sequence length (`seq_len`).
        c: Target feature/channel dimension (`feat_dim`).
        inference: Flag controlling inference mode behavior.
    """

    blocks: list[nn.Linear]
    fc1: nn.Linear
    t: int = eqx.field(static=True)
    c: int = eqx.field(static=True)
    inference: bool

    def __init__(
        self,
        in_channels: int,
        hidden_sizes: list | None,
        latent_dim: int,
        feat_dim: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Initializes the DecoderDense module.

        Args:
            in_channels: Target temporal sequence length (`seq_len`).
            hidden_sizes: List of hidden layer widths (reversed internally). Defaults to `[50, 100, 200]`.
            latent_dim: Dimensionality of the input latent vector.
            feat_dim: Number of output features/channels per time step.
            key: JAX PRNG key for initializing linear layers.
        """
        self.inference = False
        if hidden_sizes is None:
            hidden_sizes = [50, 100, 200]

        keys = jax.random.split(key, len(hidden_sizes) + 1)

        con = [latent_dim, *reversed(hidden_sizes)]

        self.blocks = [
            nn.Linear(
                con[i],
                con[i + 1],
                key=keys[i],
            )
            for i in range(len(hidden_sizes))
        ]

        self.fc1 = nn.Linear(con[-1], in_channels * feat_dim, key=keys[-1])
        self.t = in_channels
        self.c = feat_dim

    def __call__(self, x: Array, *, key: PRNGKeyArray) -> Array:
        """Decodes a latent vector into a multivariate time series.

        Args:
            x: Latent vector of shape `(latent_dim,)`.
            key: JAX PRNG key (kept for interface compatibility with `DecoderCNN`).

        Returns:
            Reconstructed time series array of shape `(seq_len, feat_dim)`.
        """
        for layer in self.blocks:
            x = jax.nn.relu(layer(x))

        return self.fc1(x).reshape(self.t, self.c)


class EncoderCNN(eqx.Module):
    """1D Convolutional encoder for TimeVAE (Desai et al., 2021).

    Applies strided 1D convolutions (`kernel_size=3`, `stride=2`) across the temporal axis
    followed by linear projections to parameterize the Gaussian latent posterior.

    Attributes:
        block: Sequential list of strided `nn.Conv1d` layers.
        fc1: Linear projection outputting posterior means (`z_mean`).
        fc2: Linear projection outputting posterior log-variances (`z_log_var`).
        inference: Default flag controlling whether sampling is bypassed.
    """

    block: list[nn.Conv1d]
    fc1: nn.Linear
    fc2: nn.Linear
    inference: bool

    def __init__(
        self,
        seq_len: int,
        feat_dim: int,
        hidden_sizes: list | None,
        latent_dim: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Initializes the EncoderCNN module.

        Args:
            seq_len: Temporal length of the input time series.
            feat_dim: Number of input features/channels per time step.
            hidden_sizes: Channel widths for each 1D convolutional layer. Defaults to `[50, 100, 200]`.
            latent_dim: Dimensionality of the latent space.
            key: JAX PRNG key for initializing convolutional and linear layers.
        """
        self.inference = False
        if hidden_sizes is None:
            hidden_sizes = [50, 100, 200]
        keys = jax.random.split(key, len(hidden_sizes) + 2)
        chans = [feat_dim] + hidden_sizes
        self.block = [
            nn.Conv1d(
                chans[i],
                chans[i + 1],
                kernel_size=3,
                stride=2,
                padding="SAME",
                key=keys[i],
            )
            for i in range(len(hidden_sizes))
        ]

        t = seq_len
        for _ in hidden_sizes:
            t = math.ceil(t / 2)
        flat_dim = hidden_sizes[-1] * t

        self.fc1 = nn.Linear(flat_dim, latent_dim, key=keys[-2])
        self.fc2 = nn.Linear(flat_dim, latent_dim, key=keys[-1])

    def __call__(
        self, x: Array, *, key: PRNGKeyArray, inference: None | bool = None
    ) -> tuple[Array, Array, Array] | Array:
        """Encodes a single time series via 1D convolutions into latent parameters or mean.

        Args:
            x: Input time series array of shape `(seq_len, feat_dim)`.
            key: JAX PRNG key for reparameterized latent sampling.
            inference: Optional override for `self.inference`. If `True`, returns only `z_mean`.

        Returns:
            If `inference` is `True`, returns `z_mean` of shape `(latent_dim,)`.
            Otherwise, returns `(z_mean, z_log_var, z)` where each element has shape `(latent_dim,)`.
        """
        x = x.T
        for layer in self.block:
            x = jax.nn.relu(layer(x))
        x = jnp.ravel(x)
        z_mean = self.fc1(x)

        if inference is None:
            inference = self.inference
        if inference:
            return z_mean
        z_log_var = self.fc2(x)

        return z_mean, z_log_var, sampling(z_mean, z_log_var, key=key)


class DecoderCNN(eqx.Module):
    """1D Transposed-Convolutional decoder for TimeVAE (Desai et al., 2021).

    Projects a latent vector to a downsampled temporal feature map, upsamples via
    strided `nn.ConvTranspose1d` layers, and applies a final linear projection to
    match the exact target sequence shape `(seq_len, feat_dim)`.

    Attributes:
        fc1: Initial linear layer projecting `latent_dim` to the flattened bottleneck map.
        blocks: Sequential list of upsampling `nn.ConvTranspose1d` layers.
        fc2: Final linear projection matching exact output dimensions `seq_len * feat_dim`.
        t: Downsampled bottleneck temporal length.
        c: Bottleneck channel count (`hidden_sizes[-1]`).
        feat_dim: Number of output features/channels per time step.
        inference: Flag controlling inference mode behavior.
    """

    fc1: nn.Linear
    blocks: list[nn.ConvTranspose1d]
    fc2: nn.Linear
    t: int = eqx.field(static=True)
    c: int = eqx.field(static=True)
    feat_dim: int = eqx.field(static=True)
    inference: bool

    def __init__(
        self,
        in_channels: int,
        hidden_sizes: list | None,
        latent_dim: int,
        feat_dim: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Initializes the DecoderCNN module.

        Args:
            in_channels: Target temporal sequence length (`seq_len`).
            hidden_sizes: Channel widths for each upsampling layer (reversed internally).
                Defaults to `[50, 100, 200]`.
            latent_dim: Dimensionality of the input latent vector.
            feat_dim: Number of output features/channels per time step.
            key: JAX PRNG key for initializing linear and transposed-conv layers.
        """
        self.inference = False
        self.feat_dim = feat_dim
        if hidden_sizes is None:
            hidden_sizes = [50, 100, 200]

        t = in_channels
        for _ in hidden_sizes:
            t = math.ceil(t / 2)
        self.t = t
        self.c = hidden_sizes[-1]

        flat_dim = hidden_sizes[-1] * t

        keys = jax.random.split(key, len(hidden_sizes) + 2)

        self.fc1 = nn.Linear(latent_dim, flat_dim, key=keys[0])

        con = [*reversed(hidden_sizes), feat_dim]

        self.blocks = [
            nn.ConvTranspose1d(
                in_channels=con[i],
                out_channels=con[i + 1],
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
                key=keys[i + 1],
            )
            for i in range(len(hidden_sizes))
        ]

        self.fc2 = nn.Linear(
            feat_dim * t * 2 ** len(hidden_sizes), in_channels * feat_dim, key=keys[-1]
        )

    def __call__(self, x: Array, *, key: PRNGKeyArray) -> Array:
        """Decodes a latent vector into a multivariate time series.

        Args:
            x: Latent vector of shape `(latent_dim,)`.
            key: JAX PRNG key (kept for interface compatibility).

        Returns:
            Reconstructed/generated time series array of shape `(seq_len, feat_dim)`.
        """
        x = jax.nn.relu(self.fc1(x)).reshape(self.c, self.t)

        for layer in self.blocks:
            x = jax.nn.relu(layer(x))

        x = jnp.ravel(x)

        return self.fc2(x).reshape(-1, self.feat_dim)


class TimeVAE(eqx.Module):
    """Variational Autoencoder for multivariate time-series generation (Desai et al., 2021).

    Supports both 1D convolutional (`mode="Conv"`) and dense MLP encoder/decoder architectures.
    During training (`inference=False`), encodes input sequences into a Gaussian latent space
    and reconstructs them; during inference (`inference=True`), decodes sampled latent vectors
    directly into synthetic time series.

    Attributes:
        encoder: `EncoderCNN` or `EncoderDense` instance.
        decoder: `DecoderCNN` or `DecoderDense` instance.
        inference: Flag controlling whether `__call__` expects input sequences (training)
            or latent noise vectors (generation).
        latent_dim: Dimensionality of the latent space.
    """

    encoder: EncoderCNN | EncoderDense
    decoder: DecoderCNN | DecoderDense
    inference: bool

    latent_dim: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        latent_dim: int,
        feat_dim: int,
        hidden_sizes: list | None = None,
        mode: str = "Conv",
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Initializes the TimeVAE model.

        Args:
            in_channels: Temporal sequence length (`seq_len`).
            latent_dim: Dimensionality of the latent space.
            feat_dim: Number of features/channels per time step.
            hidden_sizes: Hidden layer channel/unit dimensions. Defaults to `[50, 100, 200]`.
            mode: Architecture backbone, either `"Conv"` for 1D CNNs or `"Dense"` for MLPs.
            key: JAX PRNG key split between encoder and decoder initialization.
        """
        self.inference = False
        self.latent_dim = latent_dim
        subkey1, subkey2 = jax.random.split(key)
        if mode == "Conv":
            self.encoder = EncoderCNN(
                in_channels, feat_dim, hidden_sizes, latent_dim, key=subkey1
            )
            self.decoder = DecoderCNN(
                in_channels, hidden_sizes, latent_dim, feat_dim, key=subkey2
            )
        else:
            self.encoder = EncoderDense(
                in_channels, hidden_sizes, latent_dim, feat_dim, key=subkey1
            )
            self.decoder = DecoderDense(
                in_channels, hidden_sizes, latent_dim, feat_dim, key=subkey2
            )

    def noise(self, key: PRNGKeyArray, n: int) -> Array:
        """Samples a batch of standard normal prior latent vectors.

        Args:
            key: JAX PRNG key for random sampling.
            n: Batch size (number of latent vectors to sample).

        Returns:
            Gaussian noise array of shape `(n, latent_dim)`.
        """
        return jax.random.normal(key, (n, self.latent_dim))

    def __call__(
        self, x: Array, *, key: PRNGKeyArray, inference: None | bool = None
    ) -> tuple[Array, Array, Array] | Array:
        """Runs either synthetic generation (inference) or reconstruction (training).

        Args:
            x: If `inference=True`, a latent vector of shape `(latent_dim,)`.
                If `inference=False`, an input time series of shape `(seq_len, feat_dim)`.
            key: JAX PRNG key forwarded to encoder sampling and decoder.
            inference: Optional override for `self.inference`.

        Returns:
            If `inference` is `True`, returns generated time series of shape `(seq_len, feat_dim)`.
            Otherwise, returns `(out, z_mean, z_log_var)` containing the reconstructed sequence
            of shape `(seq_len, feat_dim)` and posterior parameters of shape `(latent_dim,)`.
        """
        if inference is None:
            inference = self.inference
        if inference:
            # z = self.encoder(x, key=key)
            return self.decoder(x, key=key)
        else:
            z_mean, z_log_var, z = self.encoder(x, key=key)
            out = self.decoder(z, key=key)
            return out, z_mean, z_log_var

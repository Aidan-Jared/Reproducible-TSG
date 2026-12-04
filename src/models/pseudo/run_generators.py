"""Batch execution runner for STEB-style intensity-modulated perturbation sweeps.

Generates and atomically saves `.npy` datasets across unary transformations, binary
real/synthetic mixtures, and STL recombinations over a grid of intensities $k \\in [0, 1]$.

Based on the paper:
    Michael Stenger, Robert Leppich, André Bauer, and Samuel Kounev,
    "STEB: In Search of the Best Evaluation Approach for Synthetic Time Series,"
    arXiv:2505.21160, 2025.
    arXiv: https://arxiv.org/abs/2505.21160
"""
import os

import jax
import jax.numpy as jnp

from .generators import *

UNARY = {
    "just_copy_shuffle": just_copy_shuffle,
    "subset_copy": subset_copy,
    "channel_shuffle": channel_shuffle,
    "time_shuffle": time_shuffle,
    "gaussian_noise": gaussian_noise,
    "salt_pepper": salt_pepper,
    "misalignment": misalignment,
    "moving_avg": moving_average,
    "wavelet": wavelet,
}

# need the trained model's samples as well
BINARY = {
    "copy_mixture": copy_mixture,
    "segment_copy": segment_copy,
}


def generate_all(X, X_syn, model, kappas, dir, seed, overwrite=False, **kwargs) -> None:
    """Generates and atomically saves `.npy` datasets across all perturbation methods and `kappas`.

    Iterates over all `UNARY` perturbations (applied to `X`), `BINARY` mixing methods
    (combining `X` and `X_syn`), and CPU-parallelized `stl_decompose` / `stl_recombine`
    sweeps, writing each output to `{dir}/{name}_k_{k}_seed_{seed}.npy`.

    Args:
        X: Real reference dataset array of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Model-generated synthetic dataset array of shape `(num_samples, seq_len, feat_dim)`.
        model: Name identifier of the generative model (appended to binary method filenames).
        kappas: 1D array or iterable of intensity values $k \\in [0, 1]$.
        dir: Output directory path where `.npy` files are written.
        seed: Integer random seed used to derive deterministic JAX PRNG keys and filenames.
        overwrite: If `False`, skips files that already exist on disk.
        **kwargs: Additional ignored keyword arguments.
    """
    os.makedirs(dir, exist_ok=True)
    base = jax.random.PRNGKey(seed)

    methods = {
        **{n: (f, (X,)) for n, f in UNARY.items()},
        **{n: (f, (X, X_syn)) for n, f in BINARY.items()},
    }

    def save(name, arr, k):
        path = os.path.join(dir, f"{name}_k_{k.item()}_seed_{seed}.npy")
        tmp = path + ".part"
        with open(tmp, "wb") as file:
            jnp.save(file, jnp.asarray(arr))
        os.replace(tmp, path)

    for j, (name, (fn, args)) in enumerate(methods.items()):
        fname = f"{name}_{model}" if name in BINARY else name
        key = jax.random.fold_in(base, j)
        keys = jax.random.split(key, len(kappas))
        for k, subkey in zip(kappas, keys):
            path = os.path.join(dir, f"{fname}_k_{k.item()}_seed_{seed}.npy")
            if os.path.exists(path) and not overwrite:
                continue
            out = fn(*args, float(k), key=subkey)
            save(fname, out, k)

    # STL: decompose once (slow, CPU), then recombine each intensity
    stl_key = jax.random.fold_in(base, len(methods))
    stl_keys = jax.random.split(stl_key, len(kappas))
    missing = [
        (k, subkey)
        for k, subkey in zip(kappas, stl_keys)
        if overwrite
        or not os.path.exists(os.path.join(dir, f"stl_k_{k.item()}_seed_{seed}.npy"))
    ]
    if missing:
        t, s, r = stl_decompose(X)
        for k, subkey in missing:
            save("stl", stl_recombine(t, s, r, float(k), key=subkey), k)


def run_generators(X: Array, X_syn: Array, **kwargs) -> None:
    """Entry point constructing a uniform grid of `steps` intensities in `[0, 1]` and running `generate_all`.

    Args:
        X: Real reference dataset array of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Model-generated synthetic dataset array of shape `(num_samples, seq_len, feat_dim)`.
        **kwargs: Configuration dictionary requiring `"steps"` (number of linearly spaced
            intensity levels in `[0.0, 1.0]`) plus arguments forwarded to `generate_all`
            (`model`, `dir`, `seed`, and optionally `overwrite`).
    """
    kappas = jnp.linspace(0.0, 1.0, kwargs["steps"])
    generate_all(X, X_syn, kappas=kappas, **kwargs)

import os
import os.path

import jax
import jax.numpy as jnp

from src.utils import Dataset

from .generators import *


def run_generators(
    train_ds: Dataset, test_ds: Dataset, *, key: PRNGKeyArray, seed: int, **kwargs
):
    X = train_ds._data
    out_dir = os.path.join(kwargs["dir"], f"seed_{seed}")
    os.makedirs(out_dir, exist_ok=True)

    steps = kwargs["steps"]
    kappas = jnp.linspace(0, 1, steps).tolist()
    for k in kappas:
        jnp.save(
            os.path.join(out_dir, f"k{k}_gaussian_noise.npy"),
            gaussian_noise(X, k, key=key),
        )

        jnp.save(
            os.path.join(out_dir, f"k{k}_salt_pepper.npy"),
            salt_pepper(X, k, key=key),
        )

        jnp.save(
            os.path.join(out_dir, f"k{k}_misalignment.npy"),
            misalignment(X, k, key=key),
        )

        jnp.save(
            os.path.join(out_dir, f"k{k}_moving_avg.npy"),
            moving_average(X, k, key=key),
        )

        jnp.save(
            os.path.join(out_dir, f"k{k}_stl.npy"),
            stl(X, k, key=key),
        )

        jnp.save(
            os.path.join(out_dir, f"k{k}_wavelet.npy"),
            wavelet(X, k, key=key),
        )

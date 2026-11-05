import os
import os.path
from operator import sub

import jax
import jax.numpy as jnp

from src.utils import Dataset

from .generators import *


def run_generators(X: Array, X_syn: Array, *, key: PRNGKeyArray, seed: int, **kwargs):
    # X = train_ds._data
    out_dir = os.path.join(kwargs["dir"], f"seed_{seed}")
    os.makedirs(out_dir, exist_ok=True)

    steps = kwargs["steps"]
    kappas = jnp.linspace(0, 1, steps).tolist()
    for k in kappas:
        jnp.save(
            os.path.join(out_dir, f"k{k}_just_copy_shuffle.npy"),
            just_copy_shuffle(X, k, key=key),
        )

        jnp.save(
            os.path.join(out_dir, f"k{k}_subset_copy.npy"), subset_copy(X, k, key=key)
        )

        jnp.save(
            os.path.join(out_dir, f"k{k}_{kwargs['model']}_copy_mixture.npy"),
            copy_mixture(X, X_syn, k, key=key),
        )

        jnp.save(
            os.path.join(out_dir, f"k{k}_{kwargs['model']}_setment_copy.npy"),
            segment_copy(X, X_syn, k, key=key),
        )

        jnp.save(
            os.path.join(out_dir, f"k{k}_channel_shuffle.npy"),
            channel_shuffle(X, k, key=key),
        )

        jnp.save(
            os.path.join(out_dir, f"k{k}_time_shuffle.npy"), time_shuffle(X, k, key=key)
        )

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

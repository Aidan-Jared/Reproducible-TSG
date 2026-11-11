import json
import os
import os.path

import equinox as eqx
import jax
import jax.numpy as jnp

from src.evaluate.utils import *
from src.evaluate.utils.ts2vec.utils import build_TS2Vec, encode_TS2Vec

from .generators import *

eval_metrics = {
    "MDD": jax.tree_util.Partial(mdd, n_bins=50),
    "ACD": jax.tree_util.Partial(acd, max_lag=64),
    "SD": sd,
    "KD": kd,
    "autocorrelation": jax.tree_util.Partial(autocorrelation, max_lag=4),
    "ED": ed,
    "DTW": dtw,
    "acs": acs,
}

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


@eqx.filter_jit  # fn is a function, so it is treated as static
def sweep(fn, args, kappas, key, batch_size=4):
    keys = jax.random.split(key, kappas.shape[0])
    body = lambda a: fn(*args, a[0], key=a[1])
    # lax.map in chunks: vmap over K materialises K copies of the data at once
    return jax.lax.map(body, (kappas, keys), batch_size=batch_size)


def generate_all(
    X, X_syn, model, kappas, dir, seed, overwrite=False, eval=True, **kwargs
):
    os.makedirs(dir, exist_ok=True)
    # kappas = jnp.asarray(kappas, dtype=jnp.float32)
    base = jax.random.PRNGKey(seed)
    resutls = {}

    jnp.save(os.path.join(dir, f"seed_{seed}_kappas.npy"), jnp.asarray(kappas))
    methods = {
        **{n: (f, (X,)) for n, f in UNARY.items()},
        **{n: (f, (X, X_syn)) for n, f in BINARY.items()},
    }

    def save(name, arr):
        jnp.save(
            os.path.join(dir, f"{name}_seed_{seed}.npy"),
            jnp.asarray(arr),
        )

    for j, (name, (fn, args)) in enumerate(methods.items()):
        fname = f"{name}_{model}" if name in BINARY else name
        if os.path.exists(os.path.join(dir, f"{fname}.npy")) and not overwrite:
            continue
        key = jax.random.fold_in(base, j)
        try:
            out = sweep(fn, args, kappas, key)  # (K, N, T, F)
        except Exception as e:  # not traceable (wavelet, etc.)
            # print(f"{name}: not vmappable ({type(e).__name__}), falling back to a loop")
            ks = jax.random.split(key, len(kappas))
            out = jnp.stack([fn(*args, float(k), key=kk) for k, kk in zip(kappas, ks)])
        if eval:
            resutls.update(eval_psuedo(X, out, fname, key=key))
        save(fname, out)

    # STL: decompose once (slow, CPU), then only the recombination is swept
    stl_path = os.path.join(dir, "stl.npy")
    if overwrite or not os.path.exists(stl_path):
        t, s, r = stl_decompose(X)
        out = sweep(
            stl_recombine, (t, s, r), kappas, jax.random.fold_in(base, len(methods))
        )
        if eval:
            resutls.update(eval_psuedo(X, out, fname, key=key))
        save("stl", out)

    if eval:
        os.makedirs(kwargs["save"], exist_ok=True)
        with open(kwargs["save"] + "_psuedo_metrics.json", "w") as f:
            json.dump(results, f)


def eval_psuedo(X: Array, X_syn: Array, fname: str, *, key: PRNGKeyArray):
    results = {}
    for j, (metric, fn) in enumerate(eval_metrics.items()):
        res = jax.vmap(fn, in_axes=(None, 0))(X, X_syn).tolist()
        results[fname] = {metric: res}
    return results


def run_generators(X: Array, X_syn: Array, eval=True, **kwargs):
    kappas = jnp.linspace(0.0, 1.0, kwargs["steps"])
    generate_all(X, X_syn, kappas=kappas, **kwargs)

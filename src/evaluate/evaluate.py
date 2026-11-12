from typing import assert_type

import jax
import jax.numpy as jnp
from jaxtyping import Array

from .utils import *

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


def eval(X: Array, X_syn: Array, metrics: list[str]):
    results = {}
    for j, (metric, fn) in enumerate(eval_metrics.items()):
        if metric not in metrics:
            continue
        res = jax.vmap(fn, in_axes=(None, 0))(X, X_syn).tolist()
        results[f"{metric}_mean"] = jnp.mean(jnp.array(res))
        results[f"{metric}_std"] = jnp.std(jnp.array(res))
    return results


def evaluate(
    X: Array,
    X_syn: Array,
    metrics: list | None = None,
    *,
    seed: int = 0,
    runs: int = 5,
    **kwargs,
) -> dict:
    if metrics is None:
        metrics = [
            "discriminative_score",
            "predictive_score",
            "FID",
            "MDD",
            "ACD",
            "SD",
            "KD",
            "ED",
            "DTW",
            "t-SNE",
            "Distribution",
            "alpha_p",
            "autocorrelation",
            "acs",
        ]
    key = jax.random.PRNGKey(seed)
    assert_type(X, Array)
    assert_type(X_syn, Array)

    # assert X.shape == X_syn.shape, "X and X_syn should be the same shape"

    results = {}

    # model-based

    if any(
        (v in ["FID", "alpha_p", "discriminative_score", "predictive_score"])
        for v in metrics
    ):
        print("=" * 100)
        print("runing model based evaluations")
        print("=" * 100)
        subkey1, subkey2 = jax.random.split(key)
        results.update(
            rnn_models(
                X,
                X_syn,
                metrics,
                cell_type="lstm",
                runs=runs,
                iterations=2000,
                batch_size=128,
                key=subkey1,
            )
        )

        results.update(
            ts2vec_metrics(
                X,
                X_syn,
                metrics,
                runs=runs,
                batch_size=8,
                lr=0.001,
                output_dims=100,
                depth=10,
                n_epochs=None,
                n_iters=None,
                temporal_unit=0,
                max_train_length=3000,
                key=subkey2,
            )
        )
    results = eval(X, X_syn, metrics)
    # plots
    if "t-SNE" in metrics:
        print("tsne plot")
        tsne_plot(X, X_syn, seed, kwargs["image_dir"])
    if "distribution" in metrics:
        print("distribution plot")
        distribution(X, X_syn, seed, kwargs["image_dir"])
    if "alpha_p" in metrics:
        print("alpha_p plot")
        alpha_p(
            results,
            seed,
            kwargs["image_dir"],
        )

    print("=" * 100)
    print("Evaluation finished")
    print("=" * 100)
    return results

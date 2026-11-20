"""
evaluate.py: compares synthetic time-series data against real data. It runs model-based, feature-based and 
distance-based metrics computed over one or more synthetic datasets, and optional plots / visualisations.
"""

from typing import assert_type

import jax
import jax.numpy as jnp
from jaxtyping import Array

from .utils import *

"""
FEATURE / DISTANCE METRICS:
maps each metric name to an evaluation function taking (X, X_syn) (which represent real and synthetic data) 
and returning a scalar. Metrics with extra settings are wrapped in jax.tree_util.Partial so they can be
passed through jax.vmap.
"""

eval_metrics = {
    "MDD": jax.tree_util.Partial(mdd, n_bins=50), # marginal distribution difference
    "ACD": jax.tree_util.Partial(acd, max_lag=64), # autocorrelation difference
    "SD": sd, # skewness difference
    "KD": kd, # kurtosis difference
    "autocorrelation": jax.tree_util.Partial(autocorrelation, max_lag=4),
    "ED": ed, # euclidean distance
    "DTW": dtw, # dynamic time warping distance
    "acs": acs, # average cosine similarity
}


def eval(X: Array, X_syn: Array, metrics: list[str]):
    """Compute feature- and distance-based evaluation metrics.

    Args:
        X: Real time-series data.
        X_syn: Synthetic time-series datasets, with the first dimension representing the number of generated datasets.
        metrics: Names of the metrics to evaluate.

    Returns:
        Dictionary containing the mean and standard deviation of each selected metric.
    """
    results = {}
    for j, (metric, fn) in enumerate(eval_metrics.items()):
        if metric not in metrics:
            continue
        res = jax.vmap(fn, in_axes=(None, 0))(X, X_syn)
        results[f"{metric}_per_generated_run"] = res.tolist()
        results[f"{metric}_mean"] = jnp.mean(res).item()
        results[f"{metric}_std"] = jnp.std(res).item()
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
    """Evaluate synthetic data against real data.
 
    Args:
        metrics: Names of the metrics to compute, defaults to all.
        seed: Seed for the random key used by the model-based metrics.
        runs: Number of repeated runs for the model-based metrics.
        **kwargs: Additional options. `image_dir` is required for visualisation.
 
    Returns:
        Dictionary mapping metric names to their values.
    """
    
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

    # model-based (runs only when at least one model-based metric is requested)
    if any(
        (v in ["FID", "alpha_p", "discriminative_score", "predictive_score"])
        for v in metrics
    ):
        print("=" * 100)
        print("running model based evaluations")
        print("=" * 100)
        subkey1, subkey2 = jax.random.split(key) # use separate random keys for the RNN and TS2Vec evaluations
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
    results.update(eval(X, X_syn, metrics)) # compute feature- and distance-based metrics, then merge results with model-based metrics

    # generate plots
    if "t-SNE" in metrics: # visualise real and synth data
        print("tsne plot")
        tsne_plot(X, X_syn, seed, kwargs["image_dir"])
    if "Distribution" in metrics: # feature distributions between real & synth data
        print("distribution plot")
        distribution(X, X_syn, seed, kwargs["image_dir"])
    if "alpha_p" in metrics: # alpha-precision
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

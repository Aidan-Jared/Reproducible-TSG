"""Orchestrates model-based, feature-based, and distance-based synthetic time-series evaluation.

Compares synthetic time-series datasets against real data across multiple evaluation
families (RNN discriminative/predictive scores, TS2Vec embedding FID and
alpha-precision/beta-coverage, marginal/autocorrelation/moment feature metrics, and
Euclidean/DTW/cosine distance metrics), and generates diagnostic visualizations.

Metric definitions and evaluation taxonomy follow:
    - Yoon et al., "Time-series Generative Adversarial Networks," NeurIPS 2019
      (discriminative and predictive scores, t-SNE visualization).
    - Alaa et al., "How Faithful is your Synthetic Data? Sample-level Metrics for
      Evaluating and Auditing Generative Models," ICML 2022
      (alpha-precision, beta-coverage, authenticity).
    - Yue et al., "TS2Vec: Towards Universal Representation of Time Series," AAAI 2022
      (self-supervised time-series representations for FID and alpha-precision).
    - Stenger et al., "STEB: In Search of the Best Evaluation Approach for Synthetic
      Time Series," arXiv:2505.21160, 2025.
"""

from typing import assert_type

import jax
import jax.numpy as jnp
from jaxtyping import Array

from .utils import *

eval_metrics = {
    "MDD": jax.tree_util.Partial(mdd, n_bins=50),  # marginal distribution difference
    "ACD": jax.tree_util.Partial(acd, max_lag=64),  # autocorrelation difference
    "SD": sd,  # skewness difference
    "KD": kd,  # kurtosis difference
    "autocorrelation": jax.tree_util.Partial(autocorrelation, max_lag=4),
    "ED": ed,  # euclidean distance
    "DTW": dtw,  # dynamic time warping distance
    "acs": acs,  # average cosine similarity
}


def eval(X: Array, X_syn: Array, metrics: list[str]) -> dict:
    """Computes vectorized feature- and distance-based metrics across generated runs.

    Args:
        X: Real time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic time-series datasets of shape `(num_runs, num_samples, seq_len, feat_dim)`.
        metrics: List of metric names to evaluate (subset of `eval_metrics` keys).

    Returns:
        Dictionary mapping `{metric}_per_generated_run`, `{metric}_mean`, and `{metric}_std`
        to their computed values across `num_runs`.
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
    """Evaluates synthetic time-series datasets against real data across requested metrics and plots.

    Runs RNN-based discriminative/predictive evaluators, trains TS2Vec encoders for
    Fréchet Distance (`FID`) and `alpha_p` auditing, computes vectorized feature/distance
    metrics via `eval`, and optionally saves PCA/t-SNE, KDE distribution, and
    alpha-precision/beta-coverage figures.

    Args:
        X: Real time-series dataset of shape `(num_samples, seq_len, feat_dim)`.
        X_syn: Synthetic time-series datasets of shape `(num_runs, num_samples, seq_len, feat_dim)`.
        metrics: Names of metrics and plots to compute. Defaults to all supported metrics:
            `["discriminative_score", "predictive_score", "FID", "MDD", "ACD", "SD", "KD",
            "ED", "DTW", "t-SNE", "Distribution", "alpha_p", "autocorrelation", "acs"]`.
        seed: Integer seed used to construct the root JAX PRNG key and seed plots.
        runs: Number of independent evaluator training runs for RNN and TS2Vec metrics.
        **kwargs: Additional options; requires `image_dir` (str) whenever `"t-SNE"`,
            `"Distribution"`, or `"alpha_p"` is included in `metrics`.

    Returns:
        Dictionary aggregating scalar means, standard deviations, per-run lists, and
        curve arrays for all requested metrics.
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
        subkey1, subkey2 = jax.random.split(
            key
        )  # use separate random keys for the RNN and TS2Vec evaluations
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
    results.update(
        eval(X, X_syn, metrics)
    )  # compute feature- and distance-based metrics, then merge results with model-based metrics

    # generate plots
    if "t-SNE" in metrics:  # visualise real and synth data
        print("tsne plot")
        tsne_plot(X, X_syn, seed, kwargs["image_dir"])
    if "Distribution" in metrics:  # feature distributions between real & synth data
        print("distribution plot")
        distribution(X, X_syn, seed, kwargs["image_dir"])
    if "alpha_p" in metrics:  # alpha-precision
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

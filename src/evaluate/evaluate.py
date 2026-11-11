import datetime
from typing import assert_type

import jax
from jaxtyping import Array

from .utils import *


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
    # print(f"Evaluating{holder}")
    now = datetime.datetime.now(datetime.UTC)

    assert_type(X, Array)
    assert_type(X_syn, Array)

    assert X.shape == X_syn.shape, "X and X_syn should be the same shape"

    results = {}

    # model-based

    if any(
        map(
            lambda v: (
                v in ["FID", "alpha_p", "discriminative_score", "predictive_score"]
            ),
            metrics,
        )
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

    # feature-based
    if "MDD" in metrics:
        print("caluculating mdd")
        results["MDD"] = mdd(X, X_syn, n_bins=50)
    if "ACD" in metrics:
        print("caluculating acd")
        results["ACD"] = acd(X, X_syn, max_lag=64)
    if "SD" in metrics:
        print("caluculating sd")
        results["SD"] = sd(X, X_syn)
    if "KD" in metrics:
        print("caluculating kd")
        results["KD"] = kd(X, X_syn)
    if "autocorrelation" in metrics:
        print("caluculating autocorrelation")
        results["autocorrelation"] = autocorrelation(X, X_syn, max_lag=4)

    # distance-based measures
    if "ED" in metrics:
        print("calculating ed")
        results["ED"] = ed(X, X_syn)
    if "DTW" in metrics:
        print("calculating dtw")
        results["DTW"] = dtw(X, X_syn)
    if "acs" in metrics:
        print("calculating acs")
        results["acs"] = acs(X, X_syn)

    # plots
    if "tsne" in metrics:
        print("tsne plot")
        tsne_plot(X, X_syn, seed, kwargs["image_dir"])
    if "distribution" in metrics:
        print("distribution plot")
        distribution(X, X_syn, seed, kwargs["image_dir"])
    if "alpha_p" in metrics:
        print("alpha_p plot")
        alpha_p(
            results,
            kwargs["image_dir"],
        )

    print("=" * 100)
    print("Evaluation finished")
    print("=" * 100)
    return results

"""
model_based_metrics.py: Provides model-based metrics for evaluating synthetic
time-series data, including discriminative and predictive scores, Fréchet distance between TS2Vec embedding 
distributions, and alpha-precision and beta-coverage.
"""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from .discriminative_predictive import RNNEval, train_discriminator, train_predictor
from .ts2vec import build_TS2Vec, encode_TS2Vec, train_TS2Vec


# @partial(jax.jit, static_argnames="k")
def _knn(q: Array, x: Array, k: int) -> tuple[Array, Array]:
    """Find the k nearest neighbours of each query in a dataset.

    Args:
        q: Query embeddings.
        x: Dataset embeddings.
        k: Number of nearest neighbours to return.

    Returns:
        Tuple containing the nearest-neighbour distances and indices.
    """
    x2 = jnp.sum(x**2, axis=1)[None, :]
    distances = []
    indices = []
    for start in range(0, q.shape[0], 128):
        batch = q[start: start + 128]
        q2 = jnp.sum(batch ** 2, axis=1, keepdims=True)
        d = jnp.maximum(q2 + x2 - 2.0 * (batch @ x.T), 0.0)
        ned_d, idx = jax.lax.top_k(-d, k)
        distances.append(jnp.sqrt(-ned_d))
        indices.append(idx)
    return jnp.concatenate(distances), jnp.concatenate(indices)


def alpha_p(X: Array, X_syn: Array) -> tuple[Array,
    Array,
    Array,
    Array,
    Array,
    Array,]:
    """Calculate alpha-precision, beta-coverage, and authenticity.

    Evaluates the quality and coverage of synthetic embeddings relative to
    the distribution of real embeddings.

    Args:
        X: Real data embeddings.
        X_syn: Synthetic data embeddings.

    Returns:
        Tuple containing:
            - Alpha values.
            - Alpha-precision values across alpha levels.
            - Beta-coverage values across alpha levels.
            - Delta alpha-precision.
            - Delta beta-coverage.
            - Authenticity.
    """
    emb_center = jnp.mean(X, axis=0) # Define alpha levels and corresponding radii around the real-data centre
    alphas = jnp.linspace(0, 1, 30)
    Radii = jnp.quantile(jnp.sqrt(jnp.sum((X - emb_center) ** 2, axis=1)), alphas)

    synth_center = jnp.mean(X_syn, axis=0)

    # alpha_p_c = jnp.zeros(alphas.shape)
    # beta_c_c = jnp.zeros(alphas.shape)

    synth_to_center = jnp.linalg.norm(X_syn - emb_center, axis=1)

    real_to_real, _ = _knn(X, X, k=2)
    syn_to_real, syn_to_real_args = _knn(X_syn, X, k=1)
    real_to_real = real_to_real[:, 1]

    synth_to_synth_center = jnp.linalg.norm(X_syn - synth_center, axis=1)
    synth_radii = jnp.quantile(synth_to_synth_center, alphas)

    synth_sq = jnp.sum(X_syn ** 2, axis=1)[None, :]
    min_radius = []
    for start in range(0, X.shape[0], 128):
        real_batch = X[start: start + 128]
        distance_sq = jnp.maximum(
            jnp.sum(real_batch ** 2, axis=1, keepdims=True)
            + synth_sq
            - 2.0 * (real_batch @ X_syn.T),
            0.0,
        )
        nearby = distance_sq <= real_to_real[start: start + 128, None] ** 2
        min_radius.append(
            jnp.where(
                nearby, synth_to_synth_center[None, :], jnp.inf
            ).min(axis=1)
        )
    min_radius = jnp.concatenate(min_radius)

    def _radii(Radii: Array, synth_radius: Array):
        # Alpha-precision: proportion of synthetic embeddings within the real-data radius
        precision_audit_mask = synth_to_center <= Radii
        alpha_precision = jnp.mean(precision_audit_mask)

        # Beta-coverage: real embeddings covered by the selected synthetic support
        beta_coverage = jnp.mean(min_radius <= synth_radius)
        return alpha_precision, beta_coverage

    alpha_p_c, beta_c_c = jax.vmap(_radii, in_axes=(0, 0))(Radii, synth_radii)

    authen = real_to_real[syn_to_real_args.squeeze()] < syn_to_real.squeeze()
    authenticity = jnp.mean(authen)

    Delta_precision_alpha = 1 - jnp.sum(jnp.abs(alphas - alpha_p_c) / jnp.sum(alphas))
    Delta_precision_beta = 1 - jnp.sum(jnp.abs(alphas - beta_c_c) / jnp.sum(alphas))

    return (
        alphas,
        alpha_p_c,
        beta_c_c,
        Delta_precision_alpha,
        Delta_precision_beta,
        authenticity,
    )


def _distribution(x: Array, axis=0) -> tuple[Array, Array]:
    """Calculate the mean and covariance of a dataset.

    Args:
        x: Input embeddings.
        axis: Axis along which to calculate the mean.

    Returns:
        Tuple containing the mean vector and covariance matrix.
    """
    return x.mean(axis), jnp.cov(x, rowvar=False)


def fid(X: Array, X_syn: Array) -> Array:
    """Calculate the Fréchet distance between real and synthetic embeddings.

    Args:
        X: Real data embeddings.
        X_syn: Synthetic data embeddings.

    Returns:
        Fréchet distance between the two embedding distributions.
    """
    mu1, sigma1 = _distribution(X)
    mu2, sigma2 = _distribution(X_syn)

    ssdif = jnp.sum((mu1 - mu2) ** 2)

    device = jax.devices("cpu")[0]

    covmean = jax.scipy.linalg.sqrtm(jax.device_put(sigma1 @ sigma2, device))

    covmean = jax.device_put(covmean, jax.devices()[0])

    if jnp.iscomplexobj(covmean):
        covmean = jnp.real(covmean)

    return ssdif + jnp.trace(sigma1 + sigma2 - 2.0 * covmean)


def _rnn_eval(
    X: Array,
    X_syn: Array,
    score_fn: Callable,
    cell_type: str = "lstm",
    runs: int = 5,
    iterations: int = 2000,
    batch_size: int = 128,
    *,
    key: PRNGKeyArray,
):
    """Evaluate synthetic data using a recurrent neural network.

    Args:
        score_fn: Discriminative or predictive training function.
        cell_type: Recurrent cell type.
        runs: Number of evaluation runs.
        iterations: Training iterations per run.
        batch_size: Training batch size.
        key: JAX random key.

    Returns:
        Mean and standard deviation of the evaluation scores.
    """
    if X_syn.ndim == 3:
        X_syn = jnp.expand_dims(X_syn, 0)
    seeds = jax.random.randint(key, (runs,), minval=0, maxval=jnp.inf, dtype=jnp.uint32)
    scores = []
    for seed in seeds:
        seed = seed.item()
        subkey1, subkey2, key = jax.random.split(key, 3)
        model = RNNEval(
            in_channels=X.shape[2] - 1
            if score_fn.__name__ == "train_predictor"
            else X.shape[2],
            hidden_size=(X.shape[2] - 1) // 2
            if score_fn.__name__ == "train_predictor"
            else X.shape[2] // 2,
            out_size=1,
            cell_type=cell_type,
            key=subkey1,
        )

        for i in range(X_syn.shape[0]):
            subkey2 = jax.random.fold_in(subkey2, i)
            scores.append(
                score_fn(
                    model,
                    X,
                    X_syn[i],
                    iterations=iterations,
                    batch_size=batch_size,
                    seed=seed,
                    key=subkey2,
                )
            )
    scores = jnp.array(scores).reshape(runs, X_syn.shape[0])
    return scores.mean(), scores.std(), scores


def rnn_models(
    X: Array,
    X_syn: Array,
    metrics: None | list = None,
    cell_type: str = "lstm",
    runs: int = 5,
    iterations: int = 2000,
    batch_size: int = 128,
    *,
    key: PRNGKeyArray,
) -> dict:
    """Evaluate synthetic data using discriminative and predictive RNN models.

    Args:
        metrics: Metrics to calculate.

    Returns:
        Dictionary containing the requested evaluation scores and standard
        deviations.
    """
    res = {}
    if metrics is None:
        metrics = ["discriminative_score", "predictive_score"]
    if "discriminative_score" in metrics:
        print("training discriminative model")
        dis, dis_std, dis_runs = _rnn_eval(
            X,
            X_syn,
            train_discriminator,
            cell_type,
            runs,
            iterations,
            batch_size,
            key=key,
        )
        res["discriminative_score"] = dis.item()
        res["discriminative_score_std"] = dis_std.item()
        res["discriminative_score_per_evaluator_and_generated_run"] = dis_runs.tolist()
    if "predictive_score" in metrics:
        print("training predictive model")
        pred, pred_std, pred_runs = _rnn_eval(
            X, X_syn, train_predictor, cell_type, runs, iterations, batch_size, key=key
        )
        res["predictive_score"] = pred.item()
        res["predictive_score_std"] = pred_std.item()
        res["predictive_score_per_evaluator_and_generated_run"] = pred_runs.tolist()
    return res


def ts2vec_metrics(
    X: Array,
    X_syn: Array,
    metrics: list | None = None,
    runs: int = 5,
    batch_size: int = 8,
    lr: float = 0.001,
    output_dims: int = 100,
    depth: int = 10,
    n_epochs: int | None = None,
    n_iters: int | None = None,
    temporal_unit: int = 0,
    max_train_length: int = 3000,
    *,
    key: PRNGKeyArray,
    run_seeds: Array | None = None,
):
    """Evaluate synthetic data using TS2Vec representations.

    Trains TS2Vec on real data, encodes real and synthetic time series, and
    calculates the requested embedding-based metrics.

    Args:
        runs: No. of independent TS2Vec training runs.
        batch_size: Training batch size and encoding batch size.
        lr: Learning rate.
        output_dims: TS2Vec representation dimension.
        depth: TS2Vec encoder depth.
        n_epochs: Number of training epochs.
        n_iters: Number of training iterations.
        temporal_unit: Minimum temporal unit used by TS2Vec.
        max_train_length: Maximum training sequence length.
        key: JAX random key.

    Returns:
        Dictionary containing the requested metrics and their standard
        deviations.
    """
    results = {}
    if metrics is None:
        metrics = ["alpha_p", "FID"]
    if run_seeds is None:
        run_seeds = jax.random.randint(key, (runs,), minval=0, maxval=jnp.inf, dtype=jnp.uint32)
    if "FID" in metrics:
        fids = []
    if "alpha_p" in metrics:
        alpha_p_cs = []
        beta_c_cs = []
        Delta_precision_alphas = []
        Delta_precision_betas = []
        authenticities = []

    print("training ts2vec")
    for seed in run_seeds:
        seed = seed.item()
        subkey1, subkey2, key = jax.random.split(key, 3)
        model, optim, opt_state = build_TS2Vec(
            input_dims=X.shape[-1],
            output_dims=output_dims,
            depth=depth,
            lr=lr,
            key=subkey1,
        )

        model = train_TS2Vec(
            model,
            optim,
            opt_state,
            train_data=X,
            n_epochs=n_epochs,
            n_iters=n_iters,
            batch_size=batch_size,
            temporal_unit=temporal_unit,
            max_train_length=max_train_length,
            seed=seed,
            key=subkey2,
        )

        real_encode = encode_TS2Vec(model, X, batch_size=batch_size, key=key)

        out = []
        for i in range(X_syn.shape[0]):
            out.append(encode_TS2Vec(model, X_syn[i], batch_size=batch_size, key=key))
        syn_encode = jnp.stack(out, axis=0)

        if "FID" in metrics:
            fids.append(jax.vmap(fid, in_axes=(None, 0))(real_encode, syn_encode))
        if "alpha_p" in metrics:
            for i in range(X_syn.shape[0]):
                (
                    alphas,
                    alpha_p_c,
                    beta_c_c,
                    Delta_precision_alpha,
                    Delta_precision_beta,
                    authenticity,
                ) = alpha_p(real_encode, syn_encode[i])

                alpha_p_cs.append(alpha_p_c)
                beta_c_cs.append(beta_c_c)
                Delta_precision_alphas.append(Delta_precision_alpha)
                Delta_precision_betas.append(Delta_precision_beta)
                authenticities.append(authenticity)

    if "FID" in metrics:
        fids = jnp.array(fids)
        results["fid"] = fids.mean().item()
        results["fid_std"] = fids.std().item()
        results["fid_per_evaluator_and_generated_run"] = fids.tolist()
    if "alpha_p" in metrics:
        alpha_p_cs = jnp.stack(alpha_p_cs, axis=0)
        beta_c_cs = jnp.stack(beta_c_cs, axis=0)
        Delta_precision_alphas = jnp.array(Delta_precision_alphas)
        Delta_precision_betas = jnp.array(Delta_precision_betas)
        authenticities = jnp.array(authenticities)

        results["alpha_p_c_per_evaluator_and_generated_run"] = (alpha_p_cs.reshape(runs, X_syn.shape[0], -1).tolist())
        results["beta_c_c_per_evaluator_and_generated_run"] = (beta_c_cs.reshape(runs, X_syn.shape[0], -1).tolist())
        results["Delta_precision_alphas_per_evaluator_and_generated_run"] = (Delta_precision_alphas.reshape(runs, X_syn.shape[0]).tolist())
        results["Delta_precision_betas_per_evaluator_and_generated_run"] = (Delta_precision_betas.reshape(runs, X_syn.shape[0]).tolist())
        results["authenticities_per_evaluator_and_generated_run"] = (authenticities.reshape(runs, X_syn.shape[0]).tolist())

        results["alphas"] = alphas.tolist()
        results["alpha_p_c"] = alpha_p_cs.mean(0).tolist()
        results["alpha_p_c_std"] = alpha_p_cs.std(0).tolist()
        results["beta_c_c"] = beta_c_cs.mean(0).tolist()
        results["beta_c_c_std"] = beta_c_cs.std(0).tolist()

        results["Delta_precision_alphas"] = Delta_precision_alphas.mean().item()
        results["Delta_precision_betas"] = Delta_precision_betas.mean().item()
        results["authenticities"] = authenticities.mean().item()
        results["Delta_precision_alphas_std"] = Delta_precision_alphas.std().item()
        results["Delta_precision_betas_std"] = Delta_precision_betas.std().item()
        results["authenticities_std"] = authenticities.std().item()
    return results

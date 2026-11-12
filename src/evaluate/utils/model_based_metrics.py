from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from .discriminative_predictive import RNNEval, train_discriminator, train_predictor
from .ts2vec import build_TS2Vec, encode_TS2Vec, train_TS2Vec


# @partial(jax.jit, static_argnames="k")
def _knn(q: Array, x: Array, k: int) -> tuple[Array, Array]:
    q2 = jnp.sum(q**2, axis=1, keepdims=True)
    x2 = jnp.sum(x**2, axis=1)[None, :]
    d = jnp.maximum(q2 + x2 - 2.0 * (q @ x.T), 0.0)
    ned_d, idx = jax.lax.top_k(-d, k)
    return jnp.sqrt(-ned_d), idx


def alpha_p(
    X: Array, X_syn: Array
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
]:
    emb_center = jnp.mean(X, axis=0)
    alphas = jnp.linspace(0, 1, 30)
    Radii = jnp.quantile(jnp.sqrt(jnp.sum((X - emb_center) ** 2, axis=1)), alphas)

    synth_center = jnp.mean(X_syn, axis=0)

    # alpha_p_c = jnp.zeros(alphas.shape)
    # beta_c_c = jnp.zeros(alphas.shape)

    synth_to_center = jnp.linalg.norm(X_syn - emb_center, axis=1)

    real_to_real, _ = _knn(X, X, k=2)
    real_to_syn, real_to_syn_args = _knn(X, X_syn, k=1)

    real_to_real = real_to_real[:, 1]  # .squeeze()
    real_to_syn = real_to_syn.squeeze()
    real_to_syn_args = real_to_syn_args.squeeze()

    real_synth_closets = X_syn[real_to_syn_args]

    real_synth_closets_d = jnp.linalg.norm(real_synth_closets - synth_center, axis=1)

    closets_synth_radii = jnp.quantile(real_synth_closets_d, alphas)

    def _radii(Radii: Array, closets_synth_radii: Array):
        precision_audit_mask = synth_to_center <= Radii

        alpha_precision = jnp.mean(precision_audit_mask)

        beta_coverage = jnp.mean(
            (real_to_syn <= real_to_real)
            * (real_synth_closets_d <= closets_synth_radii)
        )
        return alpha_precision, beta_coverage

    alpha_p_c, beta_c_c = jax.vmap(_radii, in_axes=(0, 0))(Radii, closets_synth_radii)

    authen = real_to_real[real_to_syn_args] < real_to_syn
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
    return x.mean(axis), jnp.cov(x, rowvar=False)


def fid(X: Array, X_syn: Array) -> Array:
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
    scores = jnp.array(scores)
    return scores.mean(), scores.std()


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
    res = {}
    if metrics is None:
        metrics = ["discriminative_score", "predictive_score"]
    if "discriminative_score" in metrics:
        print("training discriminative model")
        dis, dis_std = _rnn_eval(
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
    if "predictive_score" in metrics:
        print("training predictive model")
        pred, pred_std = _rnn_eval(
            X, X_syn, train_predictor, cell_type, runs, iterations, batch_size, key=key
        )
        res["predictive_score"] = pred.item()
        res["predictive_score_std"] = pred_std.item()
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
):
    results = {}
    if metrics is None:
        metrics = ["alpha_p", "FID"]
    seeds = jax.random.randint(key, (runs,), minval=0, maxval=jnp.inf, dtype=jnp.uint32)
    if "FID" in metrics:
        fids = []
    if "alpha_p" in metrics:
        alpha_p_cs = []
        beta_c_cs = []
        Delta_precision_alphas = []
        Delta_precision_betas = []
        authenticities = []

    print("training ts2vec")
    for seed in seeds:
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
    if "alpha_p" in metrics:
        alpha_p_cs = jnp.stack(alpha_p_cs, axis=0)
        beta_c_cs = jnp.stack(beta_c_cs, axis=0)
        Delta_precision_alphas = jnp.array(Delta_precision_alphas)
        Delta_precision_betas = jnp.array(Delta_precision_betas)
        authenticities = jnp.array(authenticities)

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

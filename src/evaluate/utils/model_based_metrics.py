from functools import partial

import jax
import jax.numpy as jnp
from jaxtyping import Array


@partial(jax.jit, static_argnames="k")
def _knn(q: Array, x: Array, k: int) -> tuple[Array, Array]:
    q2 = jnp.sum(q**2, axis=1, keepdims=True)
    x2 = jnp.sum(x**2, axis=1, keepdims=True)
    d = jnp.maximum(q2 + x2 - 2.0 * (q @ x.T), 0.0)
    ned_d, idx = jax.lax.top_k(-d, k)
    return ned_d, idx


def alpha_p(X: Array, X_syn: Array):
    emb_center = jnp.mean(X, axis=0)
    alphas = jnp.linspace(0, 1, 30)
    Radii = jnp.quantile(jnp.sqrt(jnp.sum((X - emb_center) ** 2, axis=1)), alphas)

    synth_center = jnp.mean(X_syn, axis=0)

    # alpha_p_c = jnp.zeros(alphas.shape)
    # beta_c_c = jnp.zeros(alphas.shape)

    synth_to_center = jnp.linalg.norm(X_syn - emb_center, axis=1)

    real_to_real, _ = _knn(X, X, k=2)
    real_to_syn, real_to_syn_args = _knn(X, X_syn, k=2)

    real_to_real = real_to_real[:, 1].squeeze()
    real_to_syn = real_to_syn.squeeze()
    real_to_syn_args = real_to_syn_args.squeeze()

    real_synth_closets = X_syn[real_to_syn_args]

    real_synth_closets_d = jnp.linalg.norm(real_synth_closets - synth_center, axis=1)

    closets_synth_radii = jnp.quantile(real_synth_closets_d, alphas)

    def _radii(Radii, closets_synth_radii):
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

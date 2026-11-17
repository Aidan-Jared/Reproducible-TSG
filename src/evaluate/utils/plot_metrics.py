"""
plot_metrics.py: provides visualisations for comparing real and synthetic time-series data.
Includes PCA, t-SNE, distribution and alpha-precision plots.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from jax import random as jr
from jax import vmap
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

C_REAL, C_SYN = "C0", "C1" # consistent colours

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,  # embed TrueType, avoids Type 3 font complaints
    }
)


def _subsample(X, n_max, key):
    """Randomly subsample a dataset without replacement.

    Args:
        X: Input dataset.
        n_max: Maximum number of samples to select.
        key: JAX random key.

    Returns:
        Randomly selected samples.
    """
    idx = jr.choice(key, X.shape[0], shape=(min(n_max, X.shape[0]),), replace=False)
    return X[idx]


def _save(fig, out_dir, name):
    """Save a figure as PDF and PNG.

    Args:
        fig: Matplotlib figure.
        out_dir: Directory in which to save the figure.
        name: Output PDF filename.

    Returns:
        Path to the saved PDF file.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.rsplit(".", 1)[0] + ".png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    return path


def _scatter(ax, res, n_real, title, xlabel="", ylabel="", err=None):
    """Plot real and synthetic embeddings.

    Args:
        ax: Matplotlib axes.
        res: Combined real and synthetic two-dimensional embeddings.
        n_real: Number of real embeddings.
        title: Plot title.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        err: Optional standard deviations for synthetic embedding coordinates.
    """
    # err: (n_syn, 2) std in x/y for the generated points
    if err is not None:
        syn_xy = res[n_real:]
        ax.errorbar(
            syn_xy[:, 0], syn_xy[:, 1],
            xerr=err[:, 0], yerr=err[:, 1],
            fmt="none", ecolor=C_SYN, elinewidth=0.4, alpha=0.25,
            capsize=0, zorder=1, rasterized=True,
        )
    for sl, c, lab in [
        (slice(0, n_real), C_REAL, "Original"),
        (slice(n_real, None), C_SYN, "Generated"),
    ]:
        ax.scatter(
            res[sl, 0], res[sl, 1],
            c=c, s=6, alpha=0.5, linewidths=0,
            label=lab, rasterized=True, zorder=2,
        )
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for s in ax.spines.values():
        s.set_visible(False)


def tsne_plot(
    X,
    X_syn,
    seed: int,
    out_dir: str,
    n_max: int = 1000,
    perplexity: float = 30,
    summary: str = "flatten",
    show_err: bool = True,
):
    """Visualise real and synthetic data using PCA and t-SNE.

    Args:
        X: Real time-series data.
        X_syn: Synthetic time-series datasets.
        seed: Random seed for subsampling and t-SNE.
        out_dir: Directory to save the plot to.
        n_max: Maximum number of samples to use from each dataset.
        perplexity: t-SNE perplexity parameter.
        summary: Representation used for dimensionality reduction.
            "flatten" preserves temporal and feature information, while "feature_mean" averages across features at each time step.
        show_err: Whether to display standard deviations across synthetic datasets.

    Returns:
        Path to figure.
    """
    key = jr.PRNGKey(seed)
    real, syn = (
        _subsample(X, n_max, key),
        vmap(_subsample, in_axes=(0, None, None))(X_syn, n_max, key),
    )
    real, syn = np.asarray(real), np.asarray(syn)  # (n, T, F), (S, n, T, F)

    if summary == "flatten":  # keeps temporal structure
        real = real.reshape(real.shape[0], -1)  # (n, T*F)
        syn = syn.reshape(syn.shape[0], syn.shape[1], -1)  # (S, n, T*F)
    else:  # "feature_mean", as in TimeGAN
        real = real.mean(-1)  # (n, T)
        syn = syn.mean(-1)  # (S, n, T)

    S, n_syn, D = syn.shape
    n_real = real.shape[0]

    # ---- PCA (fit on real only; project every draw) ----
    pca = PCA(n_components=2).fit(real)
    real_pca = pca.transform(real)
    syn_pca_all = np.stack([pca.transform(s) for s in syn])  # (S, n, 2)
    syn_pca, syn_pca_std = syn_pca_all.mean(0), syn_pca_all.std(0)
    pca_res = np.concatenate([real_pca, syn_pca])

    # ---- t-SNE (joint embedding of real + all draws) ----
    data = np.concatenate([real, syn.reshape(S * n_syn, D)])
    tsne_all = TSNE(
        n_components=2,
        perplexity=perplexity,
        max_iter=1000,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(data)
    real_tsne = tsne_all[:n_real]
    syn_tsne_all = tsne_all[n_real:].reshape(S, n_syn, 2)
    syn_tsne, syn_tsne_std = syn_tsne_all.mean(0), syn_tsne_all.std(0)
    tsne_res = np.concatenate([real_tsne, syn_tsne])

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2))
    ev = pca.explained_variance_ratio_
    _scatter(
        axes[0], pca_res, n_real, "PCA", f"PC1 ({ev[0]:.0%})", f"PC2 ({ev[1]:.0%})",
        err=syn_pca_std if show_err else None,
    )
    _scatter(
        axes[1], tsne_res, n_real, "t-SNE",
        err=syn_tsne_std if show_err else None,
    )

    fig.suptitle(out_dir.split("/")[-2])
    h, l = axes[0].get_legend_handles_labels()
    leg = fig.legend(
        h, l, loc="lower center", ncol=2, frameon=False,
        markerscale=3, bbox_to_anchor=(0.5, -0.04),
    )
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    fig.tight_layout()
    return _save(fig, out_dir, f"tsne_seed_{seed}.pdf")


def distribution(
    X, X_syn, seed: int, out_dir: str, n_max: int = 1000, value_range=(0, 1)
):
    """Compare real and synthetic value distributions using KDE plots.

    Args:
        seed: Random seed for subsampling.
        n_max: Maximum number of samples to use from each dataset.
        value_range: Range over which to evaluate the density estimates.
            If None, the range is determined from the observed data.

    Returns:
        Path to figure.
    """
    key = jr.PRNGKey(seed)
    # rng = np.random.default_rng(seed)
    real = _subsample(X, n_max, key).ravel()  # all values, not per-sample means
    syn = vmap(_subsample, in_axes=(0, None, None))(X_syn, n_max, key).reshape(X_syn.shape[0], -1)
    real = np.asarray(real)
    syn = np.asarray(syn)

    lo, hi = value_range if value_range is not None else (
        min(real.min(), syn.min()), max(real.max(), syn.max())
    )
    grid = np.linspace(lo, hi, 512)

    syn_dens = np.stack([gaussian_kde(s)(grid) for s in syn])  # (S, 512)
    syn_mean, syn_std = syn_dens.mean(0), syn_dens.std(0)
    
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    fig.suptitle(out_dir.split("/")[-2])
    
    ax.plot(grid, gaussian_kde(real)(grid), color=C_REAL, lw=2, label="Original")
    ax.plot(grid, syn_mean, color=C_SYN, lw=2, ls="--", label="Generated")
    ax.fill_between(
        grid,
        np.clip(syn_mean - syn_std, 0, None),  # density can't be negative
        syn_mean + syn_std,
        color=C_SYN,
        alpha=0.25,
        linewidth=0,
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(bottom=0) 
    return _save(fig, out_dir, f"distribution_seed_{seed}.pdf")


def alpha_p(results: dict, seed: int, out_dir: str, label: str = "Generated"):
    """Plot alpha-precision and beta-coverage curves.

    Args:
        results: Evaluation results containing alpha values, precision and coverage curves, and their standard deviations.
        seed: Evaluation seed used in the output filename.
        label: Label for the synthetic data.

    Returns:
        Path to figure.
    """
    alphas = np.asarray(results["alphas"])
    panels = [
        ("alpha_p_c", r"$\alpha$-precision", r"$\alpha$", r"$P_\alpha$"),
        ("beta_c_c", r"$\beta$-coverage", r"$\beta$", r"$C_\beta$"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharex=True, sharey=True)
    fig.suptitle(out_dir.split("/")[-2])
    for ax, (k, title, xl, yl) in zip(axes, panels):
        m, s = np.asarray(results[k]), np.asarray(results[k + "_std"])
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Ideal")
        ax.plot(alphas, m, color=C_SYN, lw=2, label=label)
        ax.fill_between(
            alphas,
            np.clip(m - s, 0, 1),
            np.clip(m + s, 0, 1),
            color=C_SYN,
            alpha=0.25,
            linewidth=0,
        )
        ax.set(title=title, xlabel=xl, ylabel=yl, xlim=(0, 1), ylim=(0, 1))
        ax.set_aspect("equal")
        sns.despine(ax=ax)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return _save(fig, out_dir, f"alpha_precision_seed_{seed}.pdf")

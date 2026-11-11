import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from jax.extend.mlir.dialects.sparse_tensor import out
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

C_REAL, C_SYN = "C0", "C1"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,  # embed TrueType, avoids Type 3 font complaints
    }
)


def _subsample(X, n_max, rng):
    X = np.asarray(X)
    return X[rng.choice(len(X), min(n_max, len(X)), replace=False)]


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.rsplit(".", 1)[0] + ".png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    return path


def _scatter(ax, res, n_real, title, xlabel="", ylabel=""):
    for sl, c, lab in [
        (slice(0, n_real), C_REAL, "Original"),
        (slice(n_real, None), C_SYN, "Generated"),
    ]:
        ax.scatter(
            res[sl, 0],
            res[sl, 1],
            c=c,
            s=6,
            alpha=0.5,
            linewidths=0,
            label=lab,
            rasterized=True,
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
):
    rng = np.random.default_rng(seed)
    real, syn = _subsample(X, n_max, rng), _subsample(X_syn, n_max, rng)
    if summary == "flatten":  # (N, T*F), keeps temporal structure
        real, syn = real.reshape(len(real), -1), syn.reshape(len(syn), -1)
    else:  # "feature_mean": (N, T), as in TimeGAN
        real, syn = real.mean(-1), syn.mean(-1)
    n_real = len(real)
    data = np.concatenate([real, syn])

    pca = PCA(n_components=2).fit(real)  # fit on real only
    pca_res = pca.transform(data)
    tsne_res = TSNE(
        n_components=2,
        perplexity=perplexity,
        max_iter=1000,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(data)

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2))
    ev = pca.explained_variance_ratio_
    _scatter(
        axes[0], pca_res, n_real, "PCA", f"PC1 ({ev[0]:.0%})", f"PC2 ({ev[1]:.0%})"
    )
    _scatter(axes[1], tsne_res, n_real, "t-SNE")

    fig.suptitle(out_dir.split("/")[-2])
    h, l = axes[0].get_legend_handles_labels()
    leg = fig.legend(
        h,
        l,
        loc="lower center",
        ncol=2,
        frameon=False,
        markerscale=3,
        bbox_to_anchor=(0.5, -0.04),
    )
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    fig.tight_layout()
    return _save(fig, out_dir, f"tsne_seed_{seed}.pdf")


def distribution(
    X, X_syn, seed: int, out_dir: str, n_max: int = 1000, value_range=(0, 1)
):
    rng = np.random.default_rng(seed)
    real = _subsample(X, n_max, rng).ravel()  # all values, not per-sample means
    syn = _subsample(X_syn, n_max, rng).ravel()

    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    fig.suptitle(out_dir.split("/")[-2])
    sns.kdeplot(
        real, color=C_REAL, lw=2, label="Original", ax=ax, clip=value_range, cut=0
    )
    sns.kdeplot(
        syn,
        color=C_SYN,
        lw=2,
        ls="--",
        label="Generated",
        ax=ax,
        clip=value_range,
        cut=0,
    )
    # title=out_dir.split("/")[-2]
    ax.set(xlabel="Value", ylabel="Density", xlim=value_range)
    ax.legend(frameon=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    return _save(fig, out_dir, f"distribution_seed_{seed}.pdf")


def alpha_p(results: dict, seed: int, out_dir: str, label: str = "Generated"):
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

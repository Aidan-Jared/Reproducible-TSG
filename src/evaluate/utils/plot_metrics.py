import os

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import seaborn as sns
from jaxtyping import Array, PRNGKeyArray
from sklearn.manifold import TSNE


def tsne_plot(X: Array, X_syn: Array, seed: int, out_dir: str):
    key = jax.random.PRNGKey(seed)
    sample = min(1000, X.shape[0])

    idx = jax.random.permutation(key, X.shape[0])[:sample]

    X_sub = X[idx]
    X_syn_sub = X_syn[idx]

    colors = ["C0" for i in range(sample)] + ["C1" for i in range(sample)]

    data = jnp.concatenate((X_sub, X_syn_sub), axis=0)

    tsne = TSNE(
        n_components=2, verbose=0, perplexity=30, max_iter=1000, random_state=seed
    )

    res = tsne.fit_transform(data)

    fig, ax = plt.subplots(1, 1, figsize=(2, 2))

    ax.scatter(
        res[:sample, 0],
        res[:sample, 1],
        c=colors[:sample],
        alpha=0.5,
        label="Original",
        s=5,
    )
    ax.scatter(
        res[sample:, 0],
        res[sample:, 1],
        c=colors[sample:],
        alpha=0.5,
        label="Generated",
        s=5,
    )

    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for pos in ["top", "bottom", "left", "right"]:
        ax.spines[pos].set_visible(False)

    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f"tsne_seed_{seed}.pdf")
    fig.savefig(save_path, bbox_inches="tight")


def distribution(X: Array, X_syn: Array, seed: int, out_dir: str):
    key = jax.random.PRNGKey(seed)

    sample = min(1000, X.shape[0])

    idx = jax.random.permutation(key, X.shape[0])[:sample]

    X_sub = X[idx].mean(1)
    X_syn_sub = X_syn[idx].mean(1)

    fig, ax = plt.subplots(1, 1, figsize=(2, 2))
    sns.kdeplot(X_sub.flatten(), color="C0", linewidth=2, label="Original", ax=ax)

    # Plotting KDE for generated data on the same axes
    sns.kdeplot(
        X_syn_sub.flatten(),
        color="C1",
        linewidth=2,
        linestyle="--",
        label="Generated",
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xlim(0, 1)
    for pos in ["top", "right"]:
        ax.spines[pos].set_visible(False)
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f"distribution_seed_{seed}.pdf")
    fig.savefig(save_path, bbox_inches="tight")


def alpha_p(results: dict, seed: str, out_dir: str):

    alphas = jnp.asarray(results["alphas"])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharex=True, sharey=True)
    panels = [
        ("alpha_p_c", r"$\alpha$-precision", r"$\alpha$", r"$P_\alpha$"),
        ("beta_c_c", r"$\beta$-recall", r"$\beta$", r"$R_\beta$"),
    ]
    for ax, (k, title, xl, yl) in zip(axes, panels):
        m = jnp.asarray(results[k])
        s = jnp.asarray(results[k + "_std"])
        ax.plot(alphas, m, label="Generated")
        ax.fill_between(alphas, m - s, m + s, alpha=0.25)
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Ideal")
        ax.set(title=title, xlabel=xl, ylabel=yl, xlim=(0, 1), ylim=(0, 1))
        ax.legend(frameon=False)
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f"alpha_precision_seed_{seed}.pdf")
    fig.savefig(save_path, bbox_inches="tight")

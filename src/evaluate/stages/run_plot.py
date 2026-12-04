"""Generate one evaluation plot from saved scores or source arrays."""

import argparse
import json
import re
from pathlib import Path

import jax.numpy as jnp

from src.evaluate.utils import (
    alpha_p as plot_alpha_precision,
)
from src.evaluate.utils import (
    distribution,
    tsne_plot,
)


def main():
    models = {
        "timegan": "TimeGAN",
        "timevae": "TimeVAE",
        "ttsgan": "TTSGAN",
        "diffusionts": "DiffusionTS",
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("model")
    parser.add_argument("plot", choices=("alpha_precision", "tsne", "distribution"))
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", args.model):
        parser.error("Invalid evaluation case name")
    models.setdefault(args.model, f"{args.model}_seed")

    root = Path(__file__).resolve().parents[3]
    image_dir = root / "data/results" / args.dataset / args.model
    outputs = [
        image_dir / f"{args.plot}_seed_0.{extension}" for extension in ("pdf", "png")
    ]
    if any(path.exists() for path in outputs):
        raise FileExistsError(f"Inspect existing plot files: {outputs}")
    image_dir.mkdir(parents=True, exist_ok=True)

    if args.plot == "alpha_precision":
        result_path = (
            root
            / "data/results"
            / args.dataset
            / "evaluation"
            / f"{args.model}_ts2vec_evaluation.json"
        )
        results = json.loads(result_path.read_text())
        plot_alpha_precision(results, 0, str(image_dir) + "/")
    else:
        real_path = root / "data/ori" / args.dataset / f"{args.dataset}_train.npy"
        files = [
            root
            / "results"
            / args.dataset
            / args.model
            / f"{models[args.model]}_{seed}.npy"
            for seed in (1001, 1002, 1003)
        ]
        real = jnp.load(real_path)
        synthetic = jnp.stack([jnp.load(path) for path in files])
        if synthetic.shape[1:] != real.shape:
            raise ValueError("Real and synthetic dataset shapes differ")

        if args.plot == "tsne":
            tsne_plot(real, synthetic, 0, str(image_dir) + "/")
        else:
            distribution(real, synthetic, 0, str(image_dir) + "/")

    if not all(path.is_file() for path in outputs):
        raise FileNotFoundError(f"Plot did not produce both files: {outputs}")
    print(f"Saved {outputs[0]} and {outputs[1]}", flush=True)


if __name__ == "__main__":
    main()

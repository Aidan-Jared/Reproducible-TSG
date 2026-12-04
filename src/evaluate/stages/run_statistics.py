"""Save feature and distance scores, excluding DTW, for one generator."""

import argparse
import json
import re
from pathlib import Path

import jax.numpy as jnp

from src.evaluate.evaluate import evaluate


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
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", args.model):
        parser.error("Invalid evaluation case name")
    models.setdefault(args.model, f"{args.model}_seed")

    root = Path(__file__).resolve().parents[3]
    real_path = root / "data/ori" / args.dataset / f"{args.dataset}_train.npy"
    files = [
        root
        / "results"
        / args.dataset
        / args.model
        / f"{models[args.model]}_{seed}.npy"
        for seed in (1001, 1002, 1003)
    ]
    for path in [real_path, *files]:
        if not path.is_file():
            raise FileNotFoundError(path)

    output = (
        root
        / "data/results"
        / args.dataset
        / "evaluation"
        / f"{args.model}_statistics_evaluation.json"
    )
    temporary = output.with_suffix(".json.tmp")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"Inspect existing result or temporary file: {output}")

    real = jnp.load(real_path)
    synthetic = jnp.stack([jnp.load(path) for path in files])
    if synthetic.shape[1:] != real.shape:
        raise ValueError("Real and synthetic dataset shapes differ")

    metrics = ["MDD", "ACD", "SD", "KD", "ED", "autocorrelation", "acs"]
    results = evaluate(real, synthetic, metrics=metrics, seed=0, runs=5)
    results["synthetic_files"] = [path.name for path in files]

    output.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
    temporary.replace(output)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()

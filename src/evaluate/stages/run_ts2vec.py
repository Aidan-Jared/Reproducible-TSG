"""Save one TS2Vec evaluator repetition for one dataset and generator."""

import argparse
import json
import re
from pathlib import Path

import jax
import jax.numpy as jnp

from src.evaluate.utils import ts2vec_metrics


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
    parser.add_argument("run_index", type=int, choices=range(5))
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
        / f"{args.model}_ts2vec_run_{args.run_index}.json"
    )
    temporary = output.with_suffix(".json.tmp")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"Inspect existing result or temporary file: {output}")

    real = jnp.load(real_path)
    synthetic = jnp.stack([jnp.load(path) for path in files])
    if synthetic.shape[1:] != real.shape:
        raise ValueError("Real and synthetic dataset shapes differ")

    _, initial_key = jax.random.split(jax.random.PRNGKey(0))
    seeds = jax.random.randint(
        initial_key, (5,), minval=0, maxval=jnp.inf, dtype=jnp.uint32
    )
    run_key = initial_key
    for _ in range(args.run_index):
        _, _, run_key = jax.random.split(run_key, 3)

    print(
        f"TS2Vec evaluator run {args.run_index}; seed {int(seeds[args.run_index])}",
        flush=True,
    )
    results = ts2vec_metrics(
        real,
        synthetic,
        metrics=["FID", "alpha_p"],
        runs=1,
        batch_size=8,
        lr=0.001,
        output_dims=100,
        depth=10,
        n_epochs=None,
        n_iters=None,
        temporal_unit=0,
        max_train_length=3000,
        key=run_key,
        run_seeds=seeds[args.run_index : args.run_index + 1],
    )
    results["synthetic_files"] = [path.name for path in files]
    results["evaluator_run_index"] = args.run_index
    results["evaluator_seed"] = int(seeds[args.run_index])

    output.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
    temporary.replace(output)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()

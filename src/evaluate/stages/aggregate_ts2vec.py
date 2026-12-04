"""Combine five saved TS2Vec repetitions into one evaluation result."""

import argparse
import json
import math
import re
from pathlib import Path

import jax.numpy as jnp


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
    folder = root / "data/results" / args.dataset / "evaluation"
    output = folder / f"{args.model}_ts2vec_evaluation.json"
    temporary = output.with_suffix(".json.tmp")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"Inspect existing result or temporary file: {output}")

    expected_files = [f"{models[args.model]}_{seed}.npy" for seed in (1001, 1002, 1003)]
    parts = []
    for index in range(5):
        path = folder / f"{args.model}_ts2vec_run_{index}.json"
        part = json.loads(path.read_text())
        assert part["evaluator_run_index"] == index
        assert part["synthetic_files"] == expected_files
        parts.append(part)

    alphas = parts[0]["alphas"]
    assert all(part["alphas"] == alphas for part in parts)
    results = {
        "synthetic_files": expected_files,
        "alphas": alphas,
        "evaluator_seeds": [part["evaluator_seed"] for part in parts],
    }

    fid = jnp.asarray(
        [part["fid_per_evaluator_and_generated_run"][0] for part in parts]
    )
    assert fid.shape == (5, 3)
    results["fid_per_evaluator_and_generated_run"] = fid.tolist()
    results["fid"] = fid.mean().item()
    results["fid_std"] = fid.std().item()

    for name in ("alpha_p_c", "beta_c_c"):
        values = jnp.asarray(
            [part[f"{name}_per_evaluator_and_generated_run"][0] for part in parts]
        )
        assert values.shape == (5, 3, len(alphas))
        results[f"{name}_per_evaluator_and_generated_run"] = values.tolist()
        results[name] = values.mean(axis=(0, 1)).tolist()
        results[f"{name}_std"] = values.std(axis=(0, 1)).tolist()

    for name in (
        "Delta_precision_alphas",
        "Delta_precision_betas",
        "authenticities",
    ):
        values = jnp.asarray(
            [part[f"{name}_per_evaluator_and_generated_run"][0] for part in parts]
        )
        assert values.shape == (5, 3)
        results[f"{name}_per_evaluator_and_generated_run"] = values.tolist()
        results[name] = values.mean().item()
        results[f"{name}_std"] = values.std().item()

    def finite(value):
        if isinstance(value, dict):
            return all(finite(item) for item in value.values())
        if isinstance(value, list):
            return all(finite(item) for item in value)
        if isinstance(value, (int, float)):
            return math.isfinite(value)
        return True

    assert finite(results), "Non-finite TS2Vec score"
    with temporary.open("w") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
    temporary.replace(output)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()

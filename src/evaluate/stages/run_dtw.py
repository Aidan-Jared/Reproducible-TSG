"""Calculate DTW in bounded batches and save each generated seed."""

import argparse
import json
import math
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.evaluate.utils.distance_based_metrics import dtw


def save_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    if temporary.exists():
        raise FileExistsError(f"Inspect existing temporary file: {temporary}")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    temporary.replace(path)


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
    output_dir = root / "data/results" / args.dataset / "evaluation"
    output = output_dir / f"{args.model}_dtw_evaluation.json"
    if output.exists():
        raise FileExistsError(f"Inspect existing result: {output}")

    real = np.load(real_path, mmap_mode="r")
    output_dir.mkdir(parents=True, exist_ok=True)
    batch_dtw = jax.jit(dtw)
    batch_size = 16
    scores = []
    names = []

    for seed in (1001, 1002, 1003):
        source = (
            root
            / "results"
            / args.dataset
            / args.model
            / f"{models[args.model]}_{seed}.npy"
        )
        record = output_dir / f"{args.model}_dtw_{seed}.json"
        names.append(source.name)

        synthetic = np.load(source, mmap_mode="r")
        if synthetic.shape != real.shape:
            raise ValueError(f"Real and synthetic shapes differ: {source}")

        if record.exists():
            saved = json.loads(record.read_text())
            if saved["synthetic_file"] != source.name or saved["n_samples"] != len(
                real
            ):
                raise ValueError(f"Existing seed result does not match: {record}")
            score = saved["score"]
            if not math.isfinite(score):
                raise ValueError(f"Non-finite saved score: {record}")
            print(f"Reusing {record}", flush=True)
        else:
            total = 0.0
            for start in range(0, len(real), batch_size):
                end = min(start + batch_size, len(real))
                value = float(
                    batch_dtw(
                        jnp.asarray(real[start:end]),
                        jnp.asarray(synthetic[start:end]),
                    )
                )
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite DTW for {source}, batch {start}")
                total += value * (end - start)
                if end == len(real) or end % 256 == 0:
                    print(f"{source.name}: {end}/{len(real)}", flush=True)

            score = total / len(real)
            save_json(
                record,
                {
                    "synthetic_file": source.name,
                    "n_samples": len(real),
                    "batch_size": batch_size,
                    "score": score,
                },
            )
            print(f"Saved {record}", flush=True)

        scores.append(score)

    values = jnp.asarray(scores)
    save_json(
        output,
        {
            "synthetic_files": names,
            "DTW_per_generated_run": scores,
            "DTW_mean": values.mean().item(),
            "DTW_std": values.std().item(),
        },
    )
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()

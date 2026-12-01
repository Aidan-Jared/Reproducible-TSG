"""Assemble verified metric stages into one complete evaluation JSON."""

import argparse
import json
import math
import re
from pathlib import Path


def main():
    models = {"timegan": "TimeGAN", "timevae": "TimeVAE", "ttsgan": "TTSGAN", "diffusionts": "DiffusionTS"}
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("model")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", args.model):
        parser.error("Invalid evaluation case name")
    models.setdefault(args.model, f"{args.model}_seed")

    root = Path(__file__).resolve().parents[3]
    folder = root / "data/results" / args.dataset / "evaluation"
    output = folder / f"{args.model}_full_evaluation.json"
    temporary = output.with_suffix(".json.tmp")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"Inspect existing result or temporary file: {output}")

    expected_files = [
        f"{models[args.model]}_{seed}.npy" for seed in (1001, 1002, 1003)
    ]
    results = {"synthetic_files": expected_files}
    stage_files = []

    for stage in ("rnn", "statistics", "dtw", "ts2vec"):
        path = folder / f"{args.model}_{stage}_evaluation.json"
        part = json.loads(path.read_text())
        if part.get("synthetic_files") != expected_files:
            raise ValueError(f"Unexpected synthetic files in {path}")

        for key, value in part.items():
            if key == "synthetic_files":
                continue
            if key in results:
                raise ValueError(f"Duplicate result key: {key}")
            results[key] = value
        stage_files.append(path.name)

    for metric in ("discriminative_score", "predictive_score", "fid"):
        rows = results[f"{metric}_per_evaluator_and_generated_run"]
        if len(rows) != 5 or any(len(row) != 3 for row in rows):
            raise ValueError(f"Unexpected evaluator scores for {metric}")

    for metric in ("MDD", "ACD", "SD", "KD", "ED", "DTW",
                   "autocorrelation", "acs"):
        if len(results[f"{metric}_per_generated_run"]) != 3:
            raise ValueError(f"Unexpected generated-seed scores for {metric}")

    for metric in ("alpha_p_c", "beta_c_c"):
        rows = results[f"{metric}_per_evaluator_and_generated_run"]
        if len(rows) != 5 or any(
            len(row) != 3 or any(len(curve) != 30 for curve in row)
            for row in rows
        ):
            raise ValueError(f"Unexpected curves for {metric}")

    def finite(value):
        if isinstance(value, dict):
            return all(finite(item) for item in value.values())
        if isinstance(value, list):
            return all(finite(item) for item in value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return math.isfinite(value)
        return True

    if not finite(results):
        raise ValueError("Non-finite evaluation value")

    image_dir = root / "data/results" / args.dataset / args.model
    for name in ("tsne", "distribution", "alpha_precision"):
        for extension in ("pdf", "png"):
            plot = image_dir / f"{name}_seed_0.{extension}"
            if not plot.is_file() or plot.stat().st_size == 0:
                raise FileNotFoundError(plot)

    results["source_stage_files"] = stage_files
    with temporary.open("w") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
    temporary.replace(output)
    print(f"Saved and verified {output}", flush=True)


if __name__ == "__main__":
    main()

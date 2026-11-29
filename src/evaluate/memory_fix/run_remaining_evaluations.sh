#!/usr/bin/env bash
set -euo pipefail
cd /app/Git_hub/project_aiden/time_series_evaluator
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false

check_full() {
  python3 - "$1" "$2" <<'PY'
import json
import math
import sys
from pathlib import Path

dataset, model = sys.argv[1:]
root = Path("data/results") / dataset
path = root / "evaluation" / f"{model}_full_evaluation.json"
data = json.loads(path.read_text())
label = {"timegan": "TimeGAN", "timevae": "TimeVAE", "ttsgan": "TTSGAN"}[model]
assert data["synthetic_files"] == [f"{label}_{i}.npy" for i in (1001, 1002, 1003)]
for name in ("discriminative_score", "predictive_score", "fid"):
    rows = data[f"{name}_per_evaluator_and_generated_run"]
    assert len(rows) == 5 and all(len(row) == 3 for row in rows)
for name in ("MDD", "ACD", "SD", "KD", "ED", "DTW", "autocorrelation", "acs"):
    assert len(data[f"{name}_per_generated_run"]) == 3
for name in ("alpha_p_c", "beta_c_c"):
    rows = data[f"{name}_per_evaluator_and_generated_run"]
    assert len(rows) == 5 and all(
        len(row) == 3 and all(len(curve) == 30 for curve in row)
        for row in rows
    )
for name in ("tsne", "distribution", "alpha_precision"):
    for extension in ("pdf", "png"):
        plot = root / model / f"{name}_seed_0.{extension}"
        assert plot.is_file() and plot.stat().st_size > 0, plot

def finite(value):
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, list):
        return all(finite(item) for item in value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return math.isfinite(value)
    return True

assert finite(data)
print(f"VERIFIED {dataset}/{model}", flush=True)
PY
}

run_command() {
  local result="$1" log="$2"
  shift 2
  if [ -e "$result" ]; then
    echo "REUSE $result"
  elif [ -e "$log" ]; then
    echo "Existing log without result; inspect $log"
    exit 1
  else
    echo "START $result"
    if ! "$@" > "$log" 2>&1; then
      echo "FAILED; inspect $log"
      exit 1
    fi
  fi
  test -s "$result"
  python3 -m json.tool "$result" > /dev/null
}

run_plot() {
  local dataset="$1" model="$2" name="$3" folder="$4"
  local image_dir="data/results/$dataset/$model"
  local pdf="$image_dir/${name}_seed_0.pdf"
  local png="$image_dir/${name}_seed_0.png"
  local log="$folder/${model}_${name}.log"

  if [ -s "$pdf" ] && [ -s "$png" ]; then
    echo "REUSE $dataset/$model plot $name"
  elif [ -e "$pdf" ] || [ -e "$png" ] || [ -e "$log" ]; then
    echo "Partial plot or existing log; inspect $log"
    exit 1
  else
    echo "START $dataset/$model plot $name"
    if ! .venv/bin/python -u -m src.evaluate.memory_fix.run_plot \
      "$dataset" "$model" "$name" > "$log" 2>&1; then
      echo "FAILED; inspect $log"
      exit 1
    fi
    test -s "$pdf" && test -s "$png"
  fi
}

for dataset in stock_long energy_short energy_long; do
  for model in timegan timevae ttsgan; do
    folder="data/results/$dataset/evaluation"
    mkdir -p "$folder"
    full="$folder/${model}_full_evaluation.json"

    if [ -e "$full" ]; then
      check_full "$dataset" "$model"
      continue
    fi

    for stage in rnn statistics dtw; do
      run_command "$folder/${model}_${stage}_evaluation.json" \
        "$folder/${model}_${stage}.log" \
        .venv/bin/python -u -m "src.evaluate.memory_fix.run_${stage}" \
        "$dataset" "$model"
    done

    for index in 0 1 2 3 4; do
      run_command "$folder/${model}_ts2vec_run_${index}.json" \
        "$folder/${model}_ts2vec_run_${index}.log" \
        .venv/bin/python -u -m src.evaluate.memory_fix.run_ts2vec \
        "$dataset" "$model" "$index"
    done

    run_command "$folder/${model}_ts2vec_evaluation.json" \
      "$folder/${model}_ts2vec_aggregate.log" \
      .venv/bin/python -u -m src.evaluate.memory_fix.aggregate_ts2vec \
      "$dataset" "$model"

    for name in alpha_precision tsne distribution; do
      run_plot "$dataset" "$model" "$name" "$folder"
    done

    run_command "$full" "$folder/${model}_assemble.log" \
      .venv/bin/python -u -m src.evaluate.memory_fix.assemble_evaluation \
      "$dataset" "$model"
    check_full "$dataset" "$model"
  done
done

echo "ALL NINE NEW EVALUATIONS VERIFIED"

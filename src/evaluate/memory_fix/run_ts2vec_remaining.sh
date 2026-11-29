#!/usr/bin/env bash
set -euo pipefail
cd /app/Git_hub/project_aiden/time_series_evaluator

dataset="${1:?dataset required}"
model="${2:?model required}"
folder="data/results/$dataset/evaluation"
mkdir -p "$folder"

verify() {
  python3 - "$1" "$2" <<'PY'
import json
import math
import sys
from pathlib import Path

path = Path(sys.argv[1])
index = int(sys.argv[2])
result = json.loads(path.read_text())
assert result["evaluator_run_index"] == index
assert len(result["synthetic_files"]) == 3
fid = result["fid_per_evaluator_and_generated_run"]
assert len(fid) == 1 and len(fid[0]) == 3
assert all(math.isfinite(value) for value in fid[0])
for name in ("alpha_p_c", "beta_c_c"):
    curves = result[f"{name}_per_evaluator_and_generated_run"]
    assert len(curves) == 1 and len(curves[0]) == 3
    assert all(len(curve) == 30 for curve in curves[0])
    assert all(math.isfinite(value) for curve in curves[0] for value in curve)
print(f"VERIFIED {path}", flush=True)
PY
}

verify "$folder/${model}_ts2vec_run_0.json" 0

for index in 1 2 3 4; do
  result="$folder/${model}_ts2vec_run_${index}.json"
  log="$folder/${model}_ts2vec_run_${index}.log"

  if [ -e "$result" ]; then
    verify "$result" "$index"
    continue
  fi
  if [ -e "$log" ]; then
    echo "Log exists without verified result; inspect $log"
    exit 1
  fi

  echo "START $dataset/$model TS2Vec run $index"
  env JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
    .venv/bin/python -u -m src.evaluate.memory_fix.run_ts2vec \
    "$dataset" "$model" "$index" > "$log" 2>&1

  verify "$result" "$index"
done

echo "ALL FIVE TS2VEC RUNS VERIFIED"

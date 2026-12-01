#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$(readlink -f -- "$0")")" && pwd)"
cd "$here"
root=results/mvp2_teacher
env_root=../../../../envs/isaac-lab-3.0
for package in "$env_root"/IsaacLab/source/isaaclab*; do
    export PYTHONPATH="$package:${PYTHONPATH-}"
done
export PYTHONDONTWRITEBYTECODE=1
python_bin="$env_root/.port-smoke/bin/python"

"$python_bin" - "$root" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
status = json.loads((root / "training_status.json").read_text())
if status["status"] != "completed" or not (root / "policy.pt").is_file():
    raise SystemExit("The formal training run must finish before evaluation")
PY
./mvp2_teacher.sh eval
need_control="$("$python_bin" - "$root" <<'PY'
import json
from pathlib import Path
import sys
from mvp2_report import checkpoint_audit, inadequate, training_rows
root = Path(sys.argv[1])
weak = inadequate(json.loads((root / "eval/comparison.json").read_text()))
if weak:
    audit = checkpoint_audit(training_rows(root))
    step1 = {k: audit[k] for k in ("first_window", "last_window")}
    (root / "eval/troubleshooting_step1.json").write_text(json.dumps(step1, indent=2) + "\n")
print("yes" if weak else "no")
PY
)"
if [[ "$need_control" == yes ]]; then
    if [[ ! -f "$root/half_weight_diagnostic/policy.pt" ]]; then
        ./mvp2_teacher.sh half-weight-diagnostic > "$root/logs/half_weight_train.log" 2>&1
    fi
    ./mvp2_teacher.sh eval --diagnostic
    if [[ -f "$root/checkpoints/iteration_0100.pt" ]]; then
        control="$root/same_budget_main_diagnostic"
        mkdir -p "$control"
        if [[ ! -e "$control/policy.pt" ]]; then
            ln -s ../checkpoints/iteration_0100.pt "$control/policy.pt"
        fi
        ./mvp2_teacher.sh eval-case E0 83 --same-budget-main > "$root/logs/eval_matched_weight_008.log" 2>&1
    fi
fi
"$python_bin" mvp2_report.py "$root"

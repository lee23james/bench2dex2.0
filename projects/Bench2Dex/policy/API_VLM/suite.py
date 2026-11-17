"""Serial evaluation over the release task catalog, with native result aggregation."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import yaml

from .launch import ROOT, build_plan


def release_tasks():
    return list(dict.fromkeys(re.findall(r"`([0-9]+_[a-z0-9_]+)\.yaml`", (ROOT / "scenes/task.md").read_text())))


def aggregate(task_rows, expected_tasks, expected_episodes):
    per_task = {}
    complete = True
    for task in expected_tasks:
        rows = task_rows.get(task, [])
        valid = len(rows) == expected_episodes and not any(r.get("terminated_reason") == "error" for r in rows)
        rate = sum(bool(r["success"]) for r in rows) / len(rows) if valid else None
        per_task[task] = {"complete": valid, "episodes": len(rows), "success_rate": rate}
        complete &= valid
    return {"complete": complete, "per_task": per_task,
            "macro_success_rate": sum(x["success_rate"] for x in per_task.values()) / len(per_task) if complete and per_task else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--tasks", nargs="+", default=["06"], help="Release IDs/names, or all")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=100000000)
    parser.add_argument("--output")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text())
    catalog = release_tasks()
    tasks = catalog if args.tasks == ["all"] else []
    if args.tasks != ["all"]:
        for value in args.tasks:
            matches = [t for t in catalog if t == value or t.split("_")[0] == value.zfill(2)]
            if len(matches) != 1:
                raise SystemExit(f"Unknown/ambiguous release task: {value}")
            if matches[0] not in tasks:
                tasks.append(matches[0])
    output = Path(args.output or ROOT / "outputs/api_vlm" / f"suite_{config['experiment_name']}_{time.time_ns()}").resolve()
    plans = [build_plan(config, t, output / t, args.episodes, args.seed)[2] for t in tasks]
    print(json.dumps({"tasks": plans, "output": str(output)}, indent=2))
    if args.dry_run:
        return
    output.mkdir(parents=True, exist_ok=False)
    task_rows = {}
    for task in tasks:
        command = [sys.executable, "-m", "policy.API_VLM.launch", "--config", str(config_path),
                   "--task", task, "--episodes", str(args.episodes), "--seed", str(args.seed), "--output", str(output / task)]
        result = subprocess.run(command, cwd=ROOT)
        path = output / task / "native_results/per_episode.jsonl"
        task_rows[task] = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
        summary = aggregate(task_rows, tasks, args.episodes)
        (output / "suite_summary.json").write_text(json.dumps(summary, indent=2))
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

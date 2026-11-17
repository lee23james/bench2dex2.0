"""Prepare/check/launch the isolated Bench2Dex door-opening pilot (no Isaac imports)."""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import yaml

HERE = Path(__file__).resolve().parent
ROBOT_KEY = "multi_ur5_schunk_hand_with_flange"
OBJECT_ID = "obj_104_microwave_2"
MICROWAVE = Path("Objects/104_microwave/01_microwave/02/usd_decomposition_linux/mobility.usd")
ROBOT = Path("Robots_p/ur5+schunk_hand/usd/Multi_UR5_schunk_hand_with_flange.usd")


def make_task(source: dict, assets: Path) -> dict:
    """Extract just the fixed microwave, preserving v1 articulation parameters."""
    asset = copy.deepcopy(source["assets"]["a104_microwave"])
    asset["path"] = str((assets / MICROWAVE).resolve())
    # The source starts slightly open; this pilot must start closed.
    asset["spawn"]["joint_pos"]["joint_0"] = 0.0
    obj = copy.deepcopy(next(o for o in source["objects"] if o["id"] == OBJECT_ID))
    obj.setdefault("joint_pos", {})["joint_0"] = 0.0
    condition = {"type": "joint_state", "object": OBJECT_ID,
                 "joint": "joint_0", "target": "open", "tolerance": 0.15}
    return {
        "description": "Open the fixed microwave door with the left hand; hold the right arm and hand at home.",
        "table": copy.deepcopy(source["table"]),
        "zones": copy.deepcopy(source["zones"]),
        "assets": {"a104_microwave": asset},
        "objects": [obj],
        "layout": {"zone": "tabletop", "objects": [OBJECT_ID], "yaw_range": [0, 0]},
        "success_conditions": [copy.deepcopy(condition)],
        "metrics": {"task_family": "articulation_door_open_pilot",
                    "terminal": {"dwell_time_s": 0.5, "raw_condition": condition},
                    "stages": [{"id": "open_door", "depends_on": [],
                                "success_condition": copy.deepcopy(condition)}]},
    }


def preflight(repo: Path, assets: Path) -> dict:
    checks = []
    for name, path in [("Bench2Dex source scene", repo / "scenes/44_microwave_bowl_loading.yaml"),
                       ("Bench2Dex scene builder", repo / "build/scene_builder.py"),
                       ("microwave USD", assets / MICROWAVE), ("UR5 + Schunk USD", assets / ROBOT)]:
        checks.append({"name": name, "ok": path.is_file(), "path": str(path)})
    versions = {}
    for package in ["isaaclab", "isaacsim", "torch", "PyYAML", "numpy"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
        checks.append({"name": package, "ok": versions[package] is not None})
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=15)
        checks.append({"name": "NVIDIA driver", "ok": result.returncode == 0,
                       "detail": (result.stdout + result.stderr).strip()})
    except (OSError, subprocess.TimeoutExpired) as exc:
        checks.append({"name": "NVIDIA driver", "ok": False, "detail": str(exc)})
    # Test in a child process, so the parent stays safe to launch Isaac later.
    result = subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.is_available()); "
                             "raise SystemExit(0 if torch.cuda.is_available() else 1)"],
                            capture_output=True, text=True, timeout=30)
    checks.append({"name": "PyTorch CUDA", "ok": result.returncode == 0,
                   "detail": (result.stdout + result.stderr).strip()})
    return {"status": "ready" if all(c["ok"] for c in checks) else "blocked",
            "python": sys.executable, "versions": versions, "checks": checks,
            "note": "Checks root USD files only; referenced meshes/materials require simulator validation."}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["check", "run"])
    p.add_argument("--repo", type=Path, default=Path("/home/guagua/Bench2Dex"))
    p.add_argument("--assets", type=Path, default=Path("/home/guagua/dex2bench_dataset"))
    p.add_argument("--output", type=Path, default=HERE / "outputs")
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--resets", type=int, default=2)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--targets", type=Path, help="Optional left-joint target NPZ; see README.")
    a = p.parse_args()
    if a.steps < 1 or a.resets < 1:
        p.error("steps and resets must be positive")
    a.repo, a.assets, a.output = a.repo.resolve(), a.assets.resolve(), a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=True)
    source_path = a.repo / "scenes/44_microwave_bowl_loading.yaml"
    if source_path.is_file():
        task = make_task(yaml.safe_load(source_path.read_text(encoding="utf-8-sig")), a.assets)
        (a.output / "task.yaml").write_text(yaml.safe_dump(task, sort_keys=False), encoding="utf-8")
    report = preflight(a.repo, a.assets)
    (a.output / "preflight.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for check in report["checks"]:
        print(f"{'OK' if check['ok'] else 'MISSING'}: {check['name']} {check.get('path', '')}")
    print(f"Report: {a.output / 'preflight.json'}")
    if report["status"] != "ready":
        print("Simulation not started: prerequisites failed.")
        return 2
    if a.mode == "check":
        return 0
    command = [sys.executable, str(HERE / "run_scene.py"), "--repo", str(a.repo),
               "--robot-usd", str(a.assets / ROBOT), "--task", str(a.output / "task.yaml"),
               "--output", str(a.output), "--steps", str(a.steps), "--resets", str(a.resets),
               "--device", "cuda:0"]
    if not a.gui:
        command.append("--headless")
    if a.targets:
        command.extend(["--targets", str(a.targets.resolve())])
    return subprocess.call(command, cwd=a.repo)


if __name__ == "__main__":
    raise SystemExit(main())

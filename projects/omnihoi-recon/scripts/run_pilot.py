"""Run real M0/M1 stages with isolated interpreters; stop on any failure."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="pilot_v1")
    p.add_argument("--all", action="store_true")
    p.add_argument("--folded-prior", action="store_true", help="Use existing annotated stationary folded intervals for object initialization")
    p.add_argument("--variant", choices=["dense", "trusted"], default="dense")
    p.add_argument("--start-stage", choices=["moge", "wilor", "object", "placement", "trusted_placement", "refinement", "comparison", "evaluation", "sequence_validation", "audit"], default="moge")
    a = p.parse_args()
    run = ROOT / "runs" / a.run
    logs = run / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", PYOPENGL_PLATFORM="egl",
               FLEX_GEMM_AUTOTUNE_MODE="never", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=str(ROOT / "src"))
    flag = ["--all"] if a.all else []
    jobs = [
        ("moge", ".venv-moge3", "infer_moge.py", flag),
        ("wilor", ".venv-refine", "infer_wilor.py", flag),
        ("object", ".venv-refine", "fit_object.py", ["--folded-prior"] if a.folded_prior else []),
        ("placement", ".venv-refine", "place_hands.py", ["--alignment-only"] if a.variant == "trusted" else []),
    ]
    if a.variant == "trusted":
        jobs.append(("trusted_placement", ".venv-refine", "place_hands_trusted.py", []))
    jobs += [
        ("refinement", ".venv-refine", "refine_pilot.py", ["--initial", a.variant]),
        ("comparison", ".venv-refine", "compare_pilot.py", ["--stage", f"refined_{a.variant}", *(["--dense"] if a.all else [])]),
        ("evaluation", ".venv-refine", "evaluate_pilot.py", []),
    ]
    if a.all and a.variant == "trusted":
        jobs.append(("sequence_validation", ".venv-refine", "validate_sequence.py", []))
    jobs.append(("audit", ".venv-refine", "audit_scene.py", []))
    status = {"requested": "full source interval prototype" if a.all else "M0/M1 keyframe pilot",
              "run": a.run, "variant": a.variant, "folded_visual_prior": a.folded_prior,
              "stages": {}, "complete": False}
    status_path = run / ("execution.json" if a.variant == "dense" else "execution_trusted.json")
    if status_path.exists():
        status["stages"] = json.loads(status_path.read_text())["stages"]
    jobs = jobs[[j[0] for j in jobs].index(a.start_stage):]
    for name, venv, script, args in jobs:
        command = [str(ROOT / venv / "bin/python"), "-u", str(ROOT / "scripts" / script), "--run", a.run, *args]
        start = time.monotonic()
        print("START", name, flush=True)
        with (logs / f"{name}.log").open("a") as stream:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        status["stages"][name] = {"returncode": result.returncode, "seconds": time.monotonic() - start,
                                  "log": str(logs / f"{name}.log"), "command": command}
        status_path.write_text(json.dumps(status, indent=2))
        if result.returncode:
            raise RuntimeError(f"Stage {name} failed, see {logs / (name + '.log')}")
        print("DONE", name, round(time.monotonic() - start, 1), "seconds", flush=True)
    status["complete"] = True
    status_path.write_text(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()

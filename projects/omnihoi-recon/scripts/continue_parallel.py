"""Run independent per-frame trusted placement/refinement in four shards.

Requires completed dense WiLoR, pointmaps, object initialization and scene
alignment. No temporal terms exist in these original stages; sharding does not
remove a temporal constraint. Merge by source ID before rendering at source FPS.
"""
import os
import sys
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/continuous_codex_v1"
PYTHON = str(ROOT / ".venv-refine/bin/python")
raw = dict(np.load(RUN / "initialization/wilor_raw.npz"))
assert np.array_equal(raw["source_frame_idx"], np.arange(80, 325))
temporal_keys = {k for k, v in raw.items() if v.ndim and len(v) == 245}
shards = []
for i, rows in enumerate(np.array_split(np.arange(245), 4)):
    path = RUN / "shards" / str(i)
    (path / "initialization").mkdir(parents=True, exist_ok=True)
    (path / "objects").mkdir(exist_ok=True)
    (path / "logs").mkdir(exist_ok=True)
    for name in ["pointmaps", "frames"]:
        link = path / name
        if not link.exists():
            link.symlink_to(RUN / name, target_is_directory=True)
    shutil.copy2(RUN / "scene_alignment.json", path / "scene_alignment.json")
    shutil.copy2(RUN / "objects/articulated_initial.npz", path / "objects/articulated_initial.npz")
    np.savez_compressed(path / "initialization/wilor_raw.npz",
                        **{k: v[rows] if k in temporal_keys else v for k, v in raw.items()})
    shards.append((path, len(rows)))
env = os.environ.copy()
env.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", PYOPENGL_PLATFORM="egl",
           PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT / "src"))


def process(job):
    path, count = job
    for script, args in [("place_hands_trusted.py", []), ("refine_pilot.py", ["--initial", "trusted"])]:
        command = [PYTHON, "-u", str(ROOT / "scripts" / script), "--run",
                   str(path.relative_to(ROOT / "runs")), *args]
        log = path / "logs" / (script + ".log")
        with log.open("w") as output:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{command}: {log.read_text()[-3000:]}")
        print("DONE shard", path.name, script, count, "frames", flush=True)
    return str(path)


def merge(relative):
    pieces = [dict(np.load(path / relative)) for path, _ in shards]
    n = [len(p["source_frame_idx"]) for p in pieces]
    combined = {}
    for key, value in pieces[0].items():
        if value.ndim and len(value) == n[0] and all(p[key].ndim and len(p[key]) == count for p, count in zip(pieces, n)):
            combined[key] = np.concatenate([p[key] for p in pieces])
        else:
            assert all(np.array_equal(value, p[key]) for p in pieces), key
            combined[key] = value
    assert np.array_equal(combined["source_frame_idx"], np.arange(80, 325))
    dest = RUN / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **combined)


with ThreadPoolExecutor(max_workers=4) as pool:
    paths = list(pool.map(process, shards))
merge("initialization/hands_trusted.npz")
merge("refined_trusted/hands.npz")
logs = []
for path, _ in shards:
    logs.extend(json.loads((path / "refined_trusted/optimization_log.json").read_text()))
(RUN / "refined_trusted/optimization_log.json").write_text(json.dumps(logs, indent=2))
shutil.copy2(shards[0][0] / "refined_trusted/method.json", RUN / "refined_trusted/method.json")
(RUN / "parallel_execution.json").write_text(json.dumps({
    "workers": 4, "shards": paths, "source_frames": list(range(80, 325)),
    "stages": ["per-frame trusted placement", "per-frame image/contact refinement"],
    "temporal_joint_optimization": False,
    "raw_dense_hand_input": str(RUN / "initialization/wilor_raw.npz"),
}, indent=2))
subprocess.run([PYTHON, "-u", str(ROOT / "scripts/render_continuous.py"),
                "--run", "continuous_codex_v1"], cwd=ROOT, env=env, check=True)

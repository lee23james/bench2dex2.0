"""Launch one auditable API-policy evaluation using Bench2Dex native scoring."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[2]


def build_plan(config, task, output, episodes=1, seed=100000000):
    scene = ROOT / "scenes" / (task.removesuffix(".yaml") + ".yaml")
    data = yaml.safe_load(scene.read_text(encoding="utf-8"))
    metrics = data.get("metrics", {})
    if config.get("episode_steps") is not None:
        steps = int(config["episode_steps"])
        source = "explicit_policy_steps"
    else:
        expert = metrics.get("expert_time_step")
        if expert is None:
            raise ValueError("Scene has no expert_time_step; set episode_steps explicitly")
        steps = math.ceil(float(expert) * 1.5 * float(config.get("budget_multiplier", 1)) / 3)
        source = "repository expert_time_step * 1.5 * budget_multiplier / 3"
    if steps < 1 or episodes < 1:
        raise ValueError("Episode and step counts must be positive")
    cfg = dict(config)
    cfg.update(policy_name="API_VLM", host="127.0.0.1", trace_dir=str(output / "api_traces"))
    cfg["skill_path"] = str((ROOT / cfg["skill_path"]).resolve())
    cmd = [sys.executable, str(ROOT / "run_policy.py"), "--policy-type", "REMOTE",
           "--policy-name", "API_VLM", "--policy-display-name", str(cfg["experiment_name"]),
           "--task", str(scene), "--enable-rgb", "--api-observations", "--active-dof",
           "--remote-host", "127.0.0.1", "--remote-port", str(cfg.get("port", 9010)),
           "--remote-timeout-s", str(float(cfg.get("timeout_s", 120)) + 30),
           "--episode-steps", str(steps), "--num-episodes", str(episodes), "--seed", str(seed),
           "--warmup-steps", "60", "--output-dir", str(output / "native_results")]
    if cfg.get("robot_key"):
        cmd += ["--robot-key", str(cfg["robot_key"])]
    if cfg.get("headless", True):
        cmd.append("--headless")
    if cfg.get("with_tactile", True):
        cmd += ["--enable-tactile", "--tactile-device", str(cfg.get("tactile_device", "cuda:0")),
                "--tactile-resolution-step", str(cfg.get("tactile_resolution_step", 4)),
                "--tactile-max-distance", str(cfg.get("tactile_max_distance_m", 0.015))]
    # Fixed profile, seed and budget are shared across all four modality/model cells.
    cmd += ["--generalization-profile", str(cfg.get("generalization_profile", "none"))]
    if cfg.get("anchor_dir"):
        cmd += ["--anchor-dir", str(cfg["anchor_dir"])]
    return cfg, cmd, {"policy_steps": steps, "physics_steps": steps * 3, "source": source,
                      "seed": seed, "episodes": episodes, "task": task}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", default="06_fruit_bowl_loading")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=100000000)
    parser.add_argument("--robot-key", help="Override the configured embodiment; use identical pairing across cells")
    parser.add_argument("--output")
    parser.add_argument("--dry-run", action="store_true", help="Print commands/budget; no API, GPU or assets required")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.robot_key:
        config["robot_key"] = args.robot_key
    output = Path(args.output or ROOT / "outputs" / "api_vlm" / f"{config['experiment_name']}_{time.time_ns()}").resolve()
    cfg, command, protocol = build_plan(config, args.task, output, args.episodes, args.seed)
    server_command = [sys.executable, str(ROOT / "script/policy_model_server.py"), "--config", str(output / "policy.yaml")]
    print(json.dumps({"protocol": protocol, "with_tactile": cfg["with_tactile"], "server": shlex.join(server_command),
                      "simulation": shlex.join(command), "output": str(output)}, indent=2))
    if args.dry_run:
        return
    if not (ROOT.parent / "dex2bench_dataset").is_dir():
        raise SystemExit("Missing /home/guagua/dex2bench_dataset: prepare native assets before a scored run")
    for field in ("api_key_env", "base_url_env", "model_env"):
        if not os.environ.get(cfg[field]) or os.environ[cfg[field]].startswith("FILL_"):
            raise SystemExit(f"Missing environment variable: {cfg[field]}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "policy.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    skill = Path(cfg["skill_path"]).read_bytes()
    (output / "skill.md").write_bytes(skill)
    cfg["skill_path"] = str(output / "skill.md")
    (output / "policy.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    diff = subprocess.check_output(["git", "diff"], cwd=ROOT)
    (output / "source.patch").write_bytes(diff)
    source_hashes = {}
    for path in [ROOT / "run_policy.py", *sorted((ROOT / "policy/API_VLM").rglob("*.py"))]:
        relative = path.relative_to(ROOT)
        raw = path.read_bytes()
        source_hashes[str(relative)] = hashlib.sha256(raw).hexdigest()
        target = output / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    protocol.update(experiment_name=cfg["experiment_name"], model=os.environ[cfg["model_env"]],
                    with_tactile=cfg["with_tactile"], skill_sha256=hashlib.sha256(skill).hexdigest(),
                    git_revision=revision, wall_clock_semantics="simulation pauses during synchronous API inference",
                    robot_key=cfg.get("robot_key"), source_sha256=source_hashes,
                    scoring="unmodified Bench2Dex native success conditions", reproduction_of_paper=False)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    with (output / "server.log").open("w") as server_log, (output / "simulation.log").open("w") as simulation_log:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", int(cfg.get("port", 9010))))
        server = subprocess.Popen(server_command, cwd=ROOT, stdout=server_log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 60
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"API policy server stopped; inspect {output / 'server.log'}")
                try:
                    with socket.create_connection(("127.0.0.1", int(cfg.get("port", 9010))), timeout=1):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Policy server startup timeout")
                    time.sleep(0.25)
            result = subprocess.run(command, cwd=ROOT, stdout=simulation_log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(result.returncode)
            rows_path = output / "native_results" / "per_episode.jsonl"
            rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()] if rows_path.exists() else []
            if len(rows) != args.episodes or any(r.get("terminated_reason") == "error" for r in rows):
                raise RuntimeError(f"Incomplete/error rollout; inspect {output / 'simulation.log'}")
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()

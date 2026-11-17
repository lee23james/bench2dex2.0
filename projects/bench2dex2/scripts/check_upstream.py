#!/usr/bin/env python3
"""Inspect Do As I Do prerequisites without installing or importing its code.

Only the requested JSON report is written. No network requests, model loading,
credential files, shell initialization, or upstream setup scripts are used.
An exit code of 2 means prerequisites are missing; it is a preflight result.
File presence is explicitly weaker than a successful import or inference run.
"""

from __future__ import annotations

import argparse
import configparser
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


SOURCES = {
    "do_as_i_do": "https://github.com/malik-group/do-as-i-do",
    "do_as_i_do_paper": "https://arxiv.org/html/2606.19333v1",
    "reconstruction": "https://github.com/malik-group/do-as-i-do/blob/main/reconstruction/README.md",
    "weight_setup": "https://github.com/malik-group/do-as-i-do/blob/main/reconstruction/setup/02_fetch_weights.sh",
    "environment_setup": "https://github.com/malik-group/do-as-i-do/blob/main/reconstruction/env/README.md",
    "paths": "https://github.com/malik-group/do-as-i-do/blob/main/reconstruction/config/paths.sh",
    "retargeting": "https://github.com/malik-group/do-as-i-do/blob/main/retargeting/README.md",
    "deployment": "https://github.com/malik-group/do-as-i-do/blob/main/deployment/README.md",
    "hawor": "https://github.com/malik-group/HaWoR",
    "hawor_output_coordinates": "https://github.com/malik-group/HaWoR/blob/main/demo.py",
    "sam3": "https://huggingface.co/facebook/sam3",
    "sam3d": "https://huggingface.co/facebook/sam-3d-objects",
    "mano": "https://mano.is.tue.mpg.de/",
    "mano_license": "https://mano.is.tue.mpg.de/license.html",
    "bootstapir": "https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.pt",
    "hand_landmarker_model": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "hawor_checkpoint": "https://huggingface.co/ThunderVVV/HaWoR/resolve/main/hawor/checkpoints/hawor.ckpt",
    "hawor_infiller": "https://huggingface.co/ThunderVVV/HaWoR/resolve/main/hawor/checkpoints/infiller.pt",
    "hawor_model_config": "https://huggingface.co/ThunderVVV/HaWoR/resolve/main/hawor/model_config.yaml",
    "hand_detector": "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt",
    "droid_checkpoint": "https://drive.google.com/file/d/1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh/view",
    "metric3d_checkpoint": "https://drive.google.com/file/d/1eT2gG-kwsVzNy5nJrbm4KC-9DbNKyLnr/view",
    "spider_paper": "https://arxiv.org/html/2511.09484v3",
    "spider": "https://github.com/facebookresearch/spider",
    "spider_dexmachina": "https://github.com/facebookresearch/spider/blob/main/docs/workflows/workflow-dexmachina.md",
    "maniptrans": "https://github.com/ManipTrans/ManipTrans",
    "maniptrans_paper": "https://arxiv.org/abs/2503.21860",
    "maniptrans_project": "https://maniptrans.github.io/",
    "mediapipe_coordinates": "https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python",
}

SAM3D_FILES = (
    "slat_generator.ckpt", "slat_encoder.ckpt", "ss_generator.ckpt",
    "ss_encoder.ckpt", "slat_decoder_mesh.ckpt", "slat_decoder_mesh.pt",
    "slat_decoder_gs.ckpt", "slat_decoder_gs_4.ckpt", "ss_decoder.ckpt",
    "ss_encoder.safetensors",
)


def command(argv: list[str]) -> dict:
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=20,
                                check=False, stdin=subprocess.DEVNULL)
        return {"command": argv, "returncode": result.returncode,
                "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": argv, "returncode": None, "error": str(exc)}


def file_probe(path: Path, *, minimum_bytes: int = 1, hash_small: bool = False) -> dict:
    result = {"path": str(path), "minimum_bytes_sanity_check": minimum_bytes,
              "content_load_verified": False}
    try:
        if path.is_symlink():
            result["symlink_target"] = str(path.resolve())
        if not path.is_file():
            result["status"] = "missing_or_not_regular_file"
            return result
        result["size_bytes"] = path.stat().st_size
        with path.open("rb") as handle:
            head = handle.read(512)
        if result["size_bytes"] < minimum_bytes:
            result["status"] = "too_small"
        elif head.startswith(b"version https://git-lfs.github.com/spec/v1"):
            result["status"] = "git_lfs_pointer"
        elif head.lstrip().lower().startswith((b"<!doctype html", b"<html")):
            result["status"] = "html_instead_of_artifact"
        else:
            result["status"] = "present_unvalidated"
        if hash_small and result["size_bytes"] <= 16 * 1024 * 1024:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            result["sha256"] = digest.hexdigest()
    except OSError as exc:
        result["status"] = "unreadable"
        result["error"] = str(exc)
    return result


def repository_probe(upstream: Path) -> dict:
    result = {"path": str(upstream), "source_url": SOURCES["do_as_i_do"]}
    if not (upstream / ".git").exists():
        result["status"] = "missing_checkout"
        return result
    head = command(["git", "-C", str(upstream), "rev-parse", "--verify", "HEAD"])
    result["head_probe"] = head
    if head["returncode"] != 0:
        result["status"] = "git_head_unreadable"
        return result
    result["head"] = head["stdout"]
    result["status"] = "checkout_present_not_runtime_verified"
    result["tracked_changes"] = command(
        ["git", "-C", str(upstream), "status", "--porcelain", "--untracked-files=no"])
    status = command(["git", "-C", str(upstream), "submodule", "status", "--recursive"])
    # Keep the command as evidence; parse the recorded commits independently
    # below so leading-space status markers are not relied upon.
    result["submodule_command"] = status
    entries = []
    gitmodules = upstream / ".gitmodules"
    if gitmodules.is_file():
        parser = configparser.ConfigParser(interpolation=None)
        parser.read(gitmodules, encoding="utf-8")
        for section in parser.sections():
            if not parser.has_option(section, "path"):
                continue
            relative = parser.get(section, "path")
            tree = command(["git", "-C", str(upstream), "ls-tree", "HEAD", "--", relative])
            match = re.search(r"^160000 commit ([0-9a-f]{40})\t", tree.get("stdout", ""))
            item = {"path": relative, "expected_commit": match.group(1) if match else None}
            # Do not accept an empty directory, or git's parent-repo fallback,
            # as an initialized submodule.
            child = upstream / relative
            if not (child / ".git").exists():
                item["status"] = "uninitialized"
            else:
                actual = command(["git", "-C", str(child), "rev-parse", "--verify", "HEAD"])
                item["actual_commit"] = actual.get("stdout") if actual["returncode"] == 0 else None
                item["status"] = ("at_recorded_commit" if item["actual_commit"] == item["expected_commit"]
                                  and item["actual_commit"] else "commit_mismatch_or_unreadable")
            entries.append(item)
    result["submodules"] = entries
    result["all_recorded_submodules_initialized"] = bool(entries) and all(
        row["status"] == "at_recorded_commit" for row in entries)
    result["pinned_sources"] = {
        key: f"https://github.com/malik-group/do-as-i-do/blob/{result['head']}/{relative}"
        for key, relative in {
            "reconstruction": "reconstruction/README.md",
            "weight_setup": "reconstruction/setup/02_fetch_weights.sh",
            "environment_setup": "reconstruction/env/README.md",
            "paths": "reconstruction/config/paths.sh",
        }.items()
    }
    return result


def required_files(upstream: Path) -> list[dict]:
    recon = upstream / "reconstruction"
    rows = []

    def add(relative: str, stage: str, source: str, *, required: bool = True,
            minimum_bytes: int = 1024, note: str = "") -> None:
        row = file_probe(recon / relative, minimum_bytes=minimum_bytes)
        row.update({"stage": stage, "required_by_default_static_camera_pipeline": required,
                    "source_url": source})
        if note:
            row["note"] = note
        rows.append(row)

    for module in ("sam-3d-objects", "Fast-SAM3D"):
        for filename in SAM3D_FILES:
            add(f"modules/{module}/checkpoints/hf/{filename}", "sam3d_mesh_or_tracking",
                SOURCES["weight_setup"])
        add(f"modules/{module}/checkpoints/hf/pipeline.yaml", "sam3d_configuration",
            SOURCES["weight_setup"], minimum_bytes=1)
    for relative in ("weights/hawor/checkpoints/hawor.ckpt",
                     "weights/hawor/checkpoints/infiller.pt", "weights/external/detector.pt"):
        add(f"modules/HaWoR/{relative}", "hand_reconstruction", SOURCES["weight_setup"])
    add("modules/HaWoR/weights/hawor/model_config.yaml", "hand_reconstruction_config",
        SOURCES["weight_setup"], minimum_bytes=1)
    for relative in ("weights/external/droid.pth",
                     "thirdparty/Metric3D/weights/metric_depth_vit_large_800k.pth"):
        add(f"modules/HaWoR/{relative}", "moving_camera_hawor", SOURCES["weight_setup"],
            required=False, note="Default upstream uses --static_camera; imports/builds may still require SLAM dependencies.")
    for relative in ("_DATA/data/mano/MANO_RIGHT.pkl", "_DATA/data_left/mano_left/MANO_LEFT.pkl"):
        add(f"modules/HaWoR/{relative}", "licensed_mano_model", SOURCES["mano"],
            note="Presence is checked; the pickle is never deserialized and license access is not inspected.")
    add("weights/tapnet/bootstapir_checkpoint_v2.pt", "point_tracking", SOURCES["bootstapir"])
    return rows


def environment_probe(upstream: Path, env_roots: list[Path]) -> list[dict]:
    names = {"ENV_SAM3": "sam3", "ENV_SAM3D": "sam3d", "ENV_HAWOR": "hawor", "ENV_TAPNET": "tapnet"}
    config = upstream / "reconstruction/config/paths.sh"
    if config.is_file():
        # Parse only literal environment names; never source an upstream shell.
        content = config.read_text(encoding="utf-8")
        for key in names:
            match = re.search(rf"^export\s+{key}=([A-Za-z0-9_.-]+)\s*(?:#.*)?$", content, re.MULTILINE)
            if match:
                names[key] = match.group(1)
    rows = []
    for key, name in names.items():
        candidates = [root / name for root in env_roots]
        prefixes = [candidate for candidate in candidates if (candidate / "bin/python").is_file()
                    and os.access(candidate / "bin/python", os.X_OK)]
        row = {"config_variable": key, "name": name, "searched_prefixes": [str(p) for p in candidates],
               "status": "missing_python_executable" if not prefixes else "interpreter_present_packages_unverified",
               "package_imports_verified": False, "source_url": SOURCES["environment_setup"]}
        if prefixes:
            row["candidate_prefixes"] = [str(p) for p in prefixes]
            row["note"] = "An executable is insufficient: imports, CUDA extensions, and inference were not run."
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--upstream", type=Path, help="Defaults to PROJECT/third_party/do-as-i-do")
    parser.add_argument("--env-root", action="append", type=Path,
                        help="Additional directory containing conda environment prefixes; repeatable")
    parser.add_argument("--output", type=Path, help="Defaults to PROJECT/runs/upstream_status.json")
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve()
    upstream = (args.upstream or root / "third_party/do-as-i-do").expanduser().resolve()
    output = (args.output or root / "runs/upstream_status.json").expanduser().resolve()
    home = Path.home()
    roots = list(dict.fromkeys(p.expanduser().resolve() for p in
                 (args.env_root or []) + [home / "miniforge3/envs", home / "miniconda3/envs",
                                         home / "anaconda3/envs", home / ".conda/envs"]))
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    repo = repository_probe(upstream)
    artifacts = required_files(upstream)
    environments = environment_probe(upstream, roots)
    blockers = []
    if not repo.get("head"):
        blockers.append("upstream_checkout_or_HEAD_missing")
    if not repo.get("all_recorded_submodules_initialized"):
        blockers.append("submodules_not_all_at_recorded_commits")
    missing = [row["path"] for row in artifacts
               if row["required_by_default_static_camera_pipeline"] and row["status"] != "present_unvalidated"]
    if missing:
        blockers.append("required_local_weight_or_configuration_files_missing_or_invalid")
    if any(row["status"] == "missing_python_executable" for row in environments):
        blockers.append("required_conda_environment_interpreters_missing")
    weights_dir = root / "weights"
    # Inspect model artifacts only. Do not read arbitrary files (for example
    # local auth configuration) just because they were placed in weights/.
    model_suffixes = {".task", ".ckpt", ".pt", ".pth", ".safetensors", ".onnx", ".pkl"}
    project_weights = ([file_probe(p, hash_small=True) for p in sorted(weights_dir.iterdir())
                        if p.suffix.lower() in model_suffixes and (p.is_file() or p.is_symlink())]
                       if weights_dir.is_dir() else [])
    for artifact in project_weights:
        if Path(artifact["path"]).name == "hand_landmarker.task":
            artifact["documented_model_source_url"] = SOURCES["hand_landmarker_model"]
            artifact["source_identity_verified"] = False
    report = {
        "schema_version": "bench2dex2.upstream-preflight.v1",
        "checked_at": now.isoformat(timespec="seconds"), "checked_date": now.date().isoformat(),
        "timezone": "Asia/Shanghai", "project_root": str(root),
        "scope": "Offline file/Git/interpreter discovery; writes only this report; no tokens or credential stores read.",
        "status": "blocked" if blockers else "prerequisites_present_runtime_unverified",
        "official_reconstruction_inference_verified": False,
        "upstream": repo, "required_artifacts": artifacts,
        "missing_or_invalid_required_artifact_paths": missing,
        "environments": environments,
        "project_weights": {"path": str(weights_dir), "files": project_weights,
                            "satisfies_official_pipeline": False,
                            "note": "A MediaPipe hand_landmarker.task is a separate frontend and does not replace HaWoR/MANO/SAM3D weights."},
        "deferred_checks": [
            {"name": "gated_SAM3_and_SAM3D_access", "status": "not_checked_no_credentials_read",
             "source_urls": [SOURCES["sam3"], SOURCES["sam3d"]]},
            {"name": "SAM3_MoGe_GeoCalib_runtime_downloads_and_cache", "status": "not_checked_offline",
             "note": "No Hugging Face or torch cache was scanned. Runtime-loaded models remain unverified."},
            {"name": "GPU_CUDA_and_32GB_VRAM", "status": "not_checked",
             "note": "Official full reconstruction requires NVIDIA GPU >=32GB; this script does not import torch or run GPU work."},
            {"name": "package_imports_native_extensions_and_actual_inference", "status": "not_run"},
        ],
        "blockers": blockers, "sources": SOURCES,
        "limitations": [
            "Nonempty readable files are present_unvalidated: no checkpoint, MANO, or model was deserialized.",
            "Missing optional moving-camera weights are reported but do not block the default static-camera branch.",
            "Only literal stock environment names and explicitly listed environment roots are inspected; custom mappings require review.",
            "No upstream setup script, network download, submodule update, installation, or simulation is executed.",
            "This report does not certify Do As I Do or a robot controller as runnable, accurate, or physically executable.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=output.parent, prefix=output.name + ".", suffix=".tmp",
                                     encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(output)
    print(json.dumps({"status": report["status"], "upstream_head": repo.get("head"),
                      "missing_required_artifacts": len(missing), "blockers": blockers,
                      "report": str(output)}, ensure_ascii=False))
    return 2 if blockers else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Download public, upstream-linked HaWoR weights without auth or model loading.

Default mode only probes source sizes. --download retrieves the four public
artifacts, validates official Git LFS SHA256 where available, and writes a
manifest. MANO is never downloaded by this helper. Optional MANO searches inspect
filenames and file sizes only, never pickle or credential contents.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request


COMPONENTS = {
    "hawor.ckpt": {
        "url": "https://huggingface.co/ThunderVVV/HaWoR/resolve/main/hawor/checkpoints/hawor.ckpt",
        "raw": "https://huggingface.co/ThunderVVV/HaWoR/raw/main/hawor/checkpoints/hawor.ckpt",
        "upstream_path": "weights/hawor/checkpoints/hawor.ckpt",
    },
    "infiller.pt": {
        "url": "https://huggingface.co/ThunderVVV/HaWoR/resolve/main/hawor/checkpoints/infiller.pt",
        "raw": "https://huggingface.co/ThunderVVV/HaWoR/raw/main/hawor/checkpoints/infiller.pt",
        "upstream_path": "weights/hawor/checkpoints/infiller.pt",
    },
    "model_config.yaml": {
        "url": "https://huggingface.co/ThunderVVV/HaWoR/resolve/main/hawor/model_config.yaml",
        "raw": "https://huggingface.co/ThunderVVV/HaWoR/raw/main/hawor/model_config.yaml",
        "upstream_path": "weights/hawor/model_config.yaml",
    },
    "detector.pt": {
        "url": "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt",
        "raw": "https://huggingface.co/spaces/rolpotamias/WiLoR/raw/main/pretrained_models/detector.pt",
        "upstream_path": "weights/external/detector.pt",
    },
}
PUBLIC_HEADERS = {"User-Agent": "Bench2Dex2-public-HaWoR-component-setup"}


def probe(name: str) -> dict:
    spec = COMPONENTS[name]
    result = {"name": name, "source_url": spec["url"], "metadata_url": spec["raw"]}
    try:
        request = urllib.request.Request(spec["url"], method="HEAD", headers=PUBLIC_HEADERS)
        with urllib.request.urlopen(request, timeout=40) as response:
            result["http_status"] = response.status
            size = response.headers.get("content-length")
            result["head_size_bytes"] = int(size) if size else None
        with urllib.request.urlopen(urllib.request.Request(spec["raw"], headers=PUBLIC_HEADERS), timeout=40) as response:
            metadata = response.read(16384)
        text = metadata.decode("utf-8")
        match = re.search(r"oid sha256:([0-9a-f]{64})\nsize (\d+)", text)
        if match:
            result["expected_sha256"] = match.group(1)
            result["expected_size_bytes"] = int(match.group(2))
            result["metadata_kind"] = "official_git_lfs_pointer"
        elif name == "model_config.yaml" and len(metadata) < 16384 and not text.lstrip().startswith("<"):
            result["expected_sha256"] = hashlib.sha256(metadata).hexdigest()
            result["expected_size_bytes"] = len(metadata)
            result["metadata_kind"] = "official_raw_config_content"
        else:
            raise ValueError("Official raw metadata is not the expected pointer/config.")
        if result["head_size_bytes"] not in (None, result["expected_size_bytes"]):
            raise ValueError("HEAD size and official raw metadata size disagree.")
        result["status"] = "public_source_metadata_verified"
    except Exception as exc:
        result["status"] = "probe_failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def download(row: dict, directory: Path) -> dict:
    row = dict(row)
    destination = directory / row["name"]
    row["path"] = str(destination)
    if row["status"] != "public_source_metadata_verified":
        return row
    if destination.is_file():
        row["sha256"] = digest(destination)
        row["size_bytes"] = destination.stat().st_size
        if row["sha256"] == row["expected_sha256"] and row["size_bytes"] == row["expected_size_bytes"]:
            row["status"] = "existing_official_sha256_verified"
            return row
        row["status"] = "existing_artifact_mismatch_not_overwritten"
        return row
    directory.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    started = time.monotonic()
    try:
        request = urllib.request.Request(row["source_url"], headers=PUBLIC_HEADERS)
        received = 0
        checksum = hashlib.sha256()
        next_progress = 256 * 1024 * 1024
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            while True:
                chunk = response.read(4 * 1024 * 1024)
                if not chunk:
                    break
                received += len(chunk)
                if received > row["expected_size_bytes"]:
                    raise ValueError("Response exceeds the verified artifact size.")
                handle.write(chunk)
                checksum.update(chunk)
                if received >= next_progress:
                    print(f"{row['name']}: {received}/{row['expected_size_bytes']} bytes", flush=True)
                    next_progress += 256 * 1024 * 1024
        row["sha256"] = checksum.hexdigest()
        row["size_bytes"] = received
        if received != row["expected_size_bytes"] or row["sha256"] != row["expected_sha256"]:
            raise ValueError("Downloaded size or SHA256 does not match official raw metadata.")
        temporary.replace(destination)
        row["status"] = "downloaded_official_sha256_verified"
        print(f"{row['name']}: verified SHA256 {row['sha256']}", flush=True)
    except Exception as exc:
        row["status"] = "download_failed"
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["partial_path"] = str(temporary)
    row["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return row


def search_mano(roots: list[Path]) -> dict:
    wanted = {"MANO_RIGHT.pkl", "MANO_LEFT.pkl"}
    candidates = []
    failures = []
    skipped = {".git", ".ssh", ".gnupg", ".codex", "node_modules"}
    for root in roots:
        def error(exc: OSError) -> None:
            failures.append({"path": exc.filename, "error_type": type(exc).__name__})
        for directory, subdirs, files in os.walk(root, topdown=True, onerror=error, followlinks=False):
            subdirs[:] = [name for name in subdirs if name not in skipped]
            for name in wanted.intersection(files):
                path = Path(directory) / name
                try:
                    candidates.append({"path": str(path), "size_bytes": path.stat().st_size,
                                       "license_entitlement_verified": False,
                                       "note": "Candidate only; no contents were read or deserialized."})
                except OSError as exc:
                    failures.append({"path": str(path), "error_type": type(exc).__name__})
    return {"searched_roots": [str(path) for path in roots], "skipped_directory_names": sorted(skipped),
            "candidates": candidates, "unreadable_paths": failures,
            "status": "candidates_require_provenance_review" if candidates else "no_local_models_found_in_scope",
            "account_or_credentials_inspected": False, "download_attempted": False,
            "official_acquisition_url": "https://mano.is.tue.mpg.de/",
            "official_license_url": "https://mano.is.tue.mpg.de/license.html"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--max-total-bytes", type=int, default=5 * 1024**3)
    parser.add_argument("--mano-search-root", action="append", type=Path, default=[])
    parser.add_argument("--link-upstream", action="store_true")
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve()
    destination = root / "weights/hawor"
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(probe, COMPONENTS))
    total = sum(row.get("expected_size_bytes", 0) for row in rows)
    print(f"Verified public artifact metadata: {total} bytes total", flush=True)
    if total > args.max_total_bytes:
        raise SystemExit("Refusing downloads: total exceeds --max-total-bytes.")
    if args.download:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            rows = list(executor.map(lambda row: download(row, destination), rows))
    if args.link_upstream:
        for row in rows:
            if row["status"] not in ("existing_official_sha256_verified", "downloaded_official_sha256_verified"):
                continue
            target = root / "third_party/do-as-i-do/reconstruction/modules/HaWoR" / COMPONENTS[row["name"]]["upstream_path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            source = destination / row["name"]
            if target.is_symlink() and target.resolve() == source.resolve():
                row["upstream_link_status"] = "already_linked"
            elif target.exists() or target.is_symlink():
                row["upstream_link_status"] = "existing_path_preserved"
            else:
                target.symlink_to(os.path.relpath(source, target.parent))
                row["upstream_link_status"] = "linked_to_verified_artifact"
            row["upstream_path"] = str(target)
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    report = {
        "schema_version": "bench2dex2.hawor-components.v1", "checked_at": now.isoformat(timespec="seconds"),
        "timezone": "Asia/Shanghai", "download_requested": args.download,
        "official_artifact_total_bytes": total, "components": rows,
        "mano": search_mano([path.expanduser().resolve() for path in args.mano_search_root]),
        "official_readme_url": "https://github.com/malik-group/HaWoR/blob/main/README.md",
        "runtime_inference_verified": False,
        "limitations": ["No MANO model or account was downloaded/accessed.",
                        "No model checkpoint was deserialized by this setup helper.",
                        "Weights verified against official source metadata do not establish inference success."],
    }
    output = root / "runs/hawor_components_status.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Manifest: {output}", flush=True)
    accepted = {"downloaded_official_sha256_verified", "existing_official_sha256_verified"} if args.download else {"public_source_metadata_verified"}
    return 0 if all(row["status"] in accepted for row in rows) else 2


if __name__ == "__main__":
    sys.exit(main())

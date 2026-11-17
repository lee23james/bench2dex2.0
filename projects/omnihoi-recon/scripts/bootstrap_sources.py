"""Independent checkouts of existing official sources, never edit old projects."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
repos = {
    "WiLoR": "/home/guagua/adadex-hoi/third_party/WiLoR",
    "MoGe": "/home/guagua/bench2dex2/third_party/MoGe",
    "FlexGEMM": "/home/guagua/bench2dex2/third_party/FlexGEMM",
    "utils3d-moge": "/home/guagua/bench2dex2/third_party/utils3d-moge",
    "nvdiffrast": "/home/guagua/adadex-hoi/third_party/nvdiffrast",
}
sources = {}
(ROOT / "third_party").mkdir(exist_ok=True)
for name, old in repos.items():
    target = ROOT / "third_party" / name
    if not target.exists():
        subprocess.run(["git", "clone", "--no-hardlinks", old, str(target)], check=True)
    def git(*args):
        return subprocess.check_output(["git", "-C", old, *args], text=True).strip()
    revision = git("rev-parse", "HEAD")
    subprocess.run(["git", "-C", str(target), "checkout", "--detach", revision], check=True)
    sources[name] = {"upstream": git("remote", "get-url", "origin"), "revision": revision,
                     "local_clone_source": old, "path": str(target)}
(ROOT / "envs").mkdir(exist_ok=True)
(ROOT / "envs/sources.json").write_text(json.dumps(sources, indent=2))

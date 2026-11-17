"""Download public paper-sized MoGe-3 ViT-G, verify HF LFS SHA256."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
cfg = json.loads((ROOT / "configs/phone_stand.json").read_text())
repo, revision = cfg["moge_model"], cfg["moge_revision"]
api = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
with urllib.request.urlopen(api, timeout=90) as f:
    metadata = json.load(f)
file = next(x for x in metadata["siblings"] if x["rfilename"] == "model.pt")
expected = file["lfs"]["sha256"]
out = ROOT / "weights/moge-3-vitg/model.pt"
out.parent.mkdir(parents=True, exist_ok=True)
partial = out.with_suffix(".partial")
if not out.exists():
    start = partial.stat().st_size if partial.exists() else 0
    url = f"https://huggingface.co/{repo}/resolve/{revision}/model.pt"
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
    with urllib.request.urlopen(req, timeout=120) as f:
        append = start > 0 and f.status == 206
        with partial.open("ab" if append else "wb") as dest:
            total = start if append else 0
            previous = total // (256 * 1024**2)
            while chunk := f.read(4 * 1024**2):
                dest.write(chunk)
                total += len(chunk)
                if total // (256 * 1024**2) != previous:
                    previous = total // (256 * 1024**2)
                    print(f"downloaded {total / 1024**3:.2f} GiB", flush=True)
    partial.replace(out)
h = hashlib.sha256()
with out.open("rb") as f:
    for chunk in iter(lambda: f.read(4 * 1024**2), b""):
        h.update(chunk)
if h.hexdigest() != expected:
    raise RuntimeError("MoGe checkpoint SHA256 mismatch")
info = {"repo": repo, "revision": revision, "file": file, "sha256": h.hexdigest()}
(out.parent / "verification.json").write_text(json.dumps(info, indent=2))
print("VERIFIED", out, h.hexdigest(), flush=True)

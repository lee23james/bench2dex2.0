"""Positive-outside body-local SDFs from independent CAD snapshot, no old fields.

Structural closed components are unioned; sub-0.2mm decorative relief (six-face
diamonds) is excluded from the optimization field and documented, not silently
treated as solid. Exact triangle diagnostics must remain separate.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import trimesh
from omnihoi_recon.common import save_json
from omnihoi_recon.geometry import Asset


def main():
    out = ROOT / "assets/phone_stand_sdf"
    out.mkdir(parents=True, exist_ok=True)
    report = {"positive_outside": True, "spacing_target_m": .001,
              "truncation_m": .012, "padding_m": .015, "bodies": {}}
    for name, whole in Asset().meshes.items():
        solids = [m for m in whole.split(only_watertight=False, repair=False) if m.is_watertight and len(m.faces) >= 12]
        if not solids:
            raise ValueError(f"No structural closed geometry for {name}")
        bounds = trimesh.util.concatenate(solids).bounds
        lo, hi = bounds + np.array([[-.015], [.015]])
        count = np.ceil((hi - lo) / .001).astype(int) + 1
        z, y, x = np.meshgrid(np.linspace(lo[2], hi[2], count[2]), np.linspace(lo[1], hi[1], count[1]),
                               np.linspace(lo[0], hi[0], count[0]), indexing="ij")
        query = np.stack([x, y, z], -1).reshape(-1, 3)
        sdf = np.full(len(query), .012)
        for m in solids:
            lower, upper = m.bounds
            rows = np.flatnonzero(((query >= lower - .012) & (query <= upper + .012)).all(1))
            for chunk in np.array_split(rows, max(1, int(np.ceil(len(rows) / 4096)))):
                q = query[chunk]
                if not len(q):
                    continue
                _, d, _ = trimesh.proximity.closest_point(m, q)
                eligible = ((q >= lower) & (q <= upper)).all(1)
                inside = np.zeros(len(q), bool)
                inside[eligible] = m.contains(q[eligible])
                sdf[chunk] = np.minimum(sdf[chunk], np.where(inside, -d, d))
        np.savez_compressed(out / f"{name}.npz", sdf_m=sdf.reshape(z.shape).astype(np.float32), lo=lo, hi=hi)
        report["bodies"][name] = {"grid_shape_zyx": list(z.shape), "structural_components": len(solids),
                  "excluded_faces": len(whole.faces) - sum(len(m.faces) for m in solids),
                  "inside_voxels": int((sdf < 0).sum()), "spacing_m": ((hi - lo) / (count - 1)).tolist()}
        save_json(out / "report.json", report)
        print("SDF", name, report["bodies"][name], flush=True)


if __name__ == "__main__":
    main()

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .common import ROOT
from .geometry import BODY_NAMES


def query_grid(points, values, lo, hi):
    """Trilinear field: xyz queries, zyx storage, positive outside.

    Outside-grid distance is nonnegative and has an escape gradient. Padding
    ensures the box boundary is exterior; no constant negative border clamping.
    """
    clipped = torch.maximum(torch.minimum(points, hi), lo)
    grid = 2 * (clipped - lo) / (hi - lo) - 1
    val = F.grid_sample(values[None, None], grid.reshape(1, 1, 1, -1, 3),
                        mode="bilinear", padding_mode="border", align_corners=True).reshape(points.shape[:-1])
    return val + (points - clipped).norm(dim=-1)


class SceneSDF:
    def __init__(self, asset, q, T_camera_base, device="cuda"):
        self.fields = []
        poses = asset.poses(q)
        for name in BODY_NAMES:
            z = np.load(ROOT / "assets/phone_stand_sdf" / f"{name}.npz")
            tensor = lambda x: torch.tensor(x, dtype=torch.float32, device=device)
            self.fields.append((name, tensor(z["sdf_m"]), tensor(z["lo"]), tensor(z["hi"]),
                                tensor(np.linalg.inv(T_camera_base @ poses[name]))))

    def __call__(self, points):
        values = []
        for name, field, lo, hi, T in self.fields:
            local = points @ T[:3, :3].T + T[:3, 3]
            values.append(query_grid(local, field, lo, hi))
        return torch.stack(values, -1).min(-1).values

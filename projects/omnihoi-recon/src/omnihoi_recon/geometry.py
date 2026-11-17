import importlib.util
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from .common import ROOT

BODY_NAMES = ["base", "arm", "tray", "hook_left", "hook_right"]


def project(points, K):
    p = np.asarray(points) @ np.asarray(K).T
    return p[..., :2] / p[..., 2:3]


def transform(points, T):
    return np.asarray(points) @ T[:3, :3].T + T[:3, 3]


def similarity(source, target, weights=None, allow_scale=True, rounds=3, trim=.1):
    """Weighted proper Sim(3), trimming residuals without altering pair identity."""
    x, y = np.asarray(source, float), np.asarray(target, float)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or len(x) < 6:
        raise ValueError("Need >=6 explicit 3D correspondence pairs")
    w0 = np.ones(len(x)) if weights is None else np.asarray(weights, float)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (w0 < 0).any() or w0.sum() <= 0:
        raise ValueError("Invalid correspondences/weights")
    keep = np.ones(len(x), bool)
    for _ in range(rounds):
        w = w0 * keep
        w /= w.sum()
        mx, my = w @ x, w @ y
        X, Y = x - mx, y - my
        U, D, Vt = np.linalg.svd((Y * w[:, None]).T @ X)
        signs = np.ones(3)
        signs[-1] = np.linalg.det(U @ Vt)
        R = (U * signs) @ Vt
        s = (D @ signs) / np.sum(w * np.sum(X**2, -1)) if allow_scale else 1.
        t = my - s * R @ mx
        residual = np.linalg.norm(s * x @ R.T + t - y, axis=-1)
        keep = residual <= np.quantile(residual, 1 - trim)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return s, T, residual, keep


class Asset:
    def __init__(self, path=None):
        self.path = Path(path or ROOT / "assets/phone_stand")
        self.design = json.loads((self.path / "design.json").read_text())
        spec = importlib.util.spec_from_file_location("omnihoi_asset_fk", self.path / "mechanism.py")
        self.fk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.fk)
        xml = ET.parse(self.path / "generated/phone_stand.xml").getroot()
        definitions = {m.attrib["name"]: self.path / "generated/meshes" / m.attrib["file"]
                       for m in xml.findall("./asset/mesh")}
        parts = {n: [] for n in BODY_NAMES}
        for body in xml.findall(".//body"):
            for geom in body.findall("./geom"):
                if geom.attrib.get("type") != "mesh" or geom.attrib.get("group", "0") == "3":
                    continue
                m = trimesh.load(definitions[geom.attrib["mesh"]], force="mesh", process=True)
                if "pos" in geom.attrib:
                    m.apply_translation(np.fromstring(geom.attrib["pos"], sep=" "))
                parts[body.attrib["name"]].append(m)
        self.meshes = {n: trimesh.util.concatenate(parts[n]) for n in BODY_NAMES}

    def poses(self, q):
        d = self.design
        pivot = [d["parameters"]["pivot_x"], 0, d["dimensions_m"]["lower_pivot_height"]]
        return self.fk.pose_transforms(d, pivot, *np.rad2deg(np.nan_to_num(q)))

    def posed(self, q, T_camera_base):
        poses = self.poses(q)
        result = {}
        for n, m in self.meshes.items():
            m = m.copy()
            m.apply_transform(T_camera_base @ poses[n])
            result[n] = m
        return result

    def whole(self, q, T_camera_base):
        return trimesh.util.concatenate(list(self.posed(q, T_camera_base).values()))


def bone_crossings(mesh, joints):
    """Finite segment intersections, with duplicate hits at mesh seams removed.

    Handles both odd and nonzero even parity. Joint order is MANO/OpenPose 21.
    Counts are a geometry diagnostic, not an image observation.
    """
    out = []
    for f in range(5):
        indices = [0] + list(range(1 + 4 * f, 5 + 4 * f))
        points = joints[indices]
        hits = []
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=-1)
        offsets = np.r_[0., np.cumsum(lengths)]
        for k, (a, b) in enumerate(zip(points[:-1], points[1:])):
            length = lengths[k]
            if length < 1e-9:
                continue
            direction = (b - a) / length
            loc, _, _ = mesh.ray.intersects_location(a[None], direction[None], multiple_hits=True)
            distances = (loc - a) @ direction
            hits.extend((offsets[k] + distances[(distances > 1e-7) & (distances < length - 1e-7)]).tolist())
        hits = np.sort(hits)
        if len(hits):
            hits = hits[np.r_[True, np.diff(hits) > 1e-5]]
        out.append({"finger": f, "crossings": len(hits),
                    "entry_to_tip_m": float(offsets[-1] - hits[0]) if len(hits) else 0.,
                    "arc_positions_m": hits.tolist()})
    return out

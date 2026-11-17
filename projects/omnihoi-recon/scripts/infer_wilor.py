"""Fresh official WiLoR inference. Old hand poses are never loaded."""
import os
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
import inspect
import json
from pathlib import Path
import sys
import time
import numpy as np
for name, value in [("bool", bool), ("int", int), ("float", float), ("complex", complex),
                    ("object", object), ("str", str), ("unicode", str)]:
    if name not in np.__dict__:
        setattr(np, name, value)
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party/WiLoR")]
import cv2
import torch
from wilor.configs import get_config
from wilor.models import WiLoR
from wilor.datasets.vitdet_dataset import ViTDetDataset
from wilor.utils import recursive_to
from wilor.utils.renderer import cam_crop_to_full
from ultralytics import YOLO
from omnihoi_recon.common import config, save_json, sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="pilot_v1")
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    cfg = config()
    run = ROOT / "runs" / a.run
    out = run / "initialization"
    out.mkdir(exist_ok=True)
    K = np.array(json.loads((run / "camera.json").read_text())["K_px"])
    torch.set_num_threads(4)
    torch.manual_seed(7)
    wc = get_config(cfg["wilor_config"], update_cachedir=False)
    wc.defrost()
    wc.MODEL.BBOX_SHAPE = [192, 256]
    wc.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS", None)
    wc.MANO.DATA_DIR = str(ROOT / "third_party/WiLoR/mano_data")
    wc.MANO.MODEL_PATH = cfg["mano_path"]
    wc.MANO.MEAN_PARAMS = str(ROOT / "third_party/WiLoR/mano_data/mano_mean_params.npz")
    wc.freeze()
    model = WiLoR(wc, init_renderer=False)
    state = torch.load(cfg["wilor_checkpoint"], map_location="cpu", weights_only=False)["state_dict"]
    missing, extra = model.load_state_dict(state, strict=False)
    if missing or extra:
        raise RuntimeError((missing, extra))
    model.eval().cuda()
    # This older official detector serializes a trusted Python model object.
    original_load = torch.load
    def detector_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)
    try:
        torch.load = detector_load
        detector = YOLO(cfg["wilor_detector"]).to("cuda")
    finally:
        torch.load = original_load
    obs = np.load(cfg["observation_masks"])
    mapping = {int(f): k for k, f in enumerate(obs["frame_indices"])}
    masks = obs["masks"]
    if obs["class_names"].tolist() != ["left_hand", "right_hand", "stand"]:
        raise ValueError("Explicit anatomical hand identities required")
    ids = list(range(80, 325)) if a.all else cfg["pilot_frames"]
    records = []
    start = time.monotonic()
    for f in ids:
        image = cv2.imread(str(run / "frames" / f"{f:06d}.png"))
        detections = detector(image, conf=.3, verbose=False)[0].boxes.data.detach().cpu().numpy()
        boxes, sources, scores = [], [], []
        for s in range(2):
            yy, xx = np.where(masks[mapping[f], s])
            if not len(xx):
                raise ValueError(f"Missing mask at frame {f}, hand {s}; explicit missing-detection handling required")
            mb = np.array([xx.min(), yy.min(), xx.max(), yy.max()], float)
            candidates = []
            for d in detections:
                b = d[:4]
                inter = np.prod(np.maximum(np.minimum(b[2:], mb[2:]) - np.maximum(b[:2], mb[:2]), 0))
                candidates.append(inter / (np.prod(b[2:] - b[:2]) + np.prod(mb[2:] - mb[:2]) - inter + 1e-9))
            best = int(np.argmax(candidates)) if candidates else -1
            if best >= 0 and candidates[best] > .15:
                boxes.append(detections[best, :4])
                sources.append(f"official_detector_with_{cfg.get('masks_source_tag', 'sam3')}_identity")
                scores.append(float(detections[best, 4]))
            else:
                boxes.append(mb)
                sources.append(f"shared_{cfg.get('masks_source_tag', 'sam3')}_bbox_fallback")
                scores.append(0.)
        ds = ViTDetDataset(wc, image, np.array(boxes), np.array([0, 1]), rescale_factor=2., fp16=False)
        batch = recursive_to(next(iter(torch.utils.data.DataLoader(ds, batch_size=2, num_workers=0))), "cuda")
        with torch.inference_mode():
            pred = model(batch)
        cam = pred["pred_cam"].clone()
        cam[:, 1] *= 2 * batch["right"] - 1
        t = cam_crop_to_full(cam, batch["box_center"].float(), batch["box_size"].float(),
                             batch["img_size"].float(), float(K[0, 0])).cpu().numpy()
        v = pred["pred_vertices"].cpu().numpy()
        j = pred["pred_keypoints_3d"].cpu().numpy()
        v[0, :, 0] *= -1
        j[0, :, 0] *= -1
        params = pred["pred_mano_params"]
        records.append({"vertices_camera_m": v + t[:, None], "joints_camera_m": j + t[:, None],
            "translation": t, "global_orient": params["global_orient"].cpu().numpy(),
            "hand_pose": params["hand_pose"].cpu().numpy(), "betas": params["betas"].cpu().numpy(),
            "bbox": np.array(boxes), "bbox_source": np.array(sources), "detector_score": np.array(scores)})
        print("WiLoR fresh", f, flush=True)
    result = {k: np.array([r[k] for r in records]) for k in records[0]}
    result.update(source_frame_idx=np.array(ids), camera_K=K, faces_right=model.mano.faces.copy(),
                  faces_left=model.mano.faces[:, ::-1].copy(), hand_order=np.array(["left", "right"]),
                  observed=np.ones((len(ids), 2), bool))
    np.savez_compressed(out / "wilor_raw.npz", **result)
    save_json(out / "wilor_provenance.json", {"checkpoint_sha256": sha256(cfg["wilor_checkpoint"]),
              "detector_sha256": sha256(cfg["wilor_detector"]), "fresh_inference": True,
              "observation_masks": cfg["observation_masks"], "masks_sha256": sha256(cfg["observation_masks"]),
              "segmentation_mode": cfg["segmentation_mode"],
              "old_hand_pose_loaded": False, "missing_keys": missing, "unexpected_keys": extra,
              "seconds": time.monotonic() - start, "K_px": K.tolist(),
              "left_convention": "canonical-right MANO parameters; mirror final vertices/joints in x before translation"})


if __name__ == "__main__":
    main()

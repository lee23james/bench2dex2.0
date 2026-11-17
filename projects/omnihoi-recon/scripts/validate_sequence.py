"""Audit dense outputs, original source time, MANO roundtrip and temporal steps."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import av
import numpy as np
import torch
from omnihoi_recon.common import config, save_json, sha256
from omnihoi_recon.mano import load_mano, run_mano
from omnihoi_recon.sequence import motion_summary, validate_timebase


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="continuous_v1")
    p.add_argument("--stage", default="refined_trusted")
    a = p.parse_args()
    cfg = config()
    run = ROOT / "runs" / a.run
    first, last = cfg["source_frame_range_inclusive"]
    ids = np.arange(first, last + 1)
    tb = np.load(run / "timebase.npz")
    np.testing.assert_array_equal(tb["source_frame_idx"], ids)
    times = tb["timestamp_s"]
    validate_timebase(ids, times)
    inputs = json.loads((run / "inputs.json").read_text())
    # Source PTS are integer microseconds, not exact multiples of 1/30.
    # Allow two source ticks for adjacent timestamp quantization; keep the
    # separate encoded-video 30fps check exact to its own rational timebase.
    source_tick_s = float(Fraction(inputs["stream"]["time_base"]))
    source_step_error_s = float(np.abs(np.diff(times) - 1/30).max())
    np.testing.assert_allclose(np.diff(times), 1/30, atol=2*source_tick_s, rtol=0)
    assert inputs["video_sha256"] == sha256(cfg["video"])
    assert inputs["masks_sha256"] == sha256(cfg["observation_masks"])
    np.testing.assert_array_equal([r["source_frame_idx"] for r in inputs["frames"]], ids)
    np.testing.assert_allclose([r["timestamp_s"] for r in inputs["frames"]], times, atol=0, rtol=0)
    np.testing.assert_array_equal([r["source_pts"] for r in inputs["frames"]], tb["source_pts"])
    for filename, digest in inputs["asset_hashes"].items():
        assert sha256(ROOT / "assets/phone_stand" / filename) == digest
        assert sha256(Path(inputs["asset_source"]) / filename) == digest
    manifest = json.loads((run / "pointmaps/inference.json").read_text())
    assert set(map(int, manifest["frames"])) == set(ids)
    assert manifest["identity"]["input_video_sha256"] == inputs["video_sha256"]
    assert manifest["identity"]["model"] == cfg["moge_model"]
    assert manifest["identity"]["num_tokens"] == cfg["moge_tokens"]
    assert manifest["identity"]["refine_steps"] == cfg["moge_refine_steps"]
    pointmap_valid = []
    for record in inputs["frames"]:
        f = record["source_frame_idx"]
        digest = sha256(run / "frames" / f"{f:06d}.png")
        assert record["rgb_sha256"] == manifest["frames"][str(f)]["rgb_sha256"] == digest
        with np.load(run / "pointmaps" / f"{f:06d}.npz") as pm:
            assert int(pm["source_frame_idx"]) == f
            assert pm["points"].shape == (540, 960, 3)
            assert np.isfinite(pm["points"][pm["valid"]]).all()
            assert (pm["points"][pm["valid"], 2] > 0).all()
            pointmap_valid.append(float(pm["valid"].mean()))
    raw = dict(np.load(run / "initialization/wilor_raw.npz"))
    provenance = json.loads((run / "initialization/wilor_provenance.json").read_text())
    assert provenance["fresh_inference"] and not provenance["old_hand_pose_loaded"]
    assert provenance["checkpoint_sha256"] == sha256(cfg["wilor_checkpoint"])
    initial = dict(np.load(run / "initialization/hands_trusted.npz"))
    refined = dict(np.load(run / a.stage / "hands.npz"))
    mano = load_mano()
    tensor = lambda x: torch.tensor(x, dtype=torch.float32, device="cuda")
    roundtrips, motion = {}, {}
    for name, z in [("raw", raw), ("trusted", initial), (a.stage, refined)]:
        np.testing.assert_array_equal(z["source_frame_idx"], ids)
        assert np.isfinite(z["vertices_camera_m"]).all() and np.isfinite(z["joints_camera_m"]).all()
        assert (z["vertices_camera_m"][..., 2] > 0).all()
        err_v, err_j = 0., 0.
        with torch.inference_mode():
            for h in range(2):
                R = z.get("mano_rotmat", np.concatenate([z["global_orient"], z["hand_pose"]], axis=2))[:, h]
                A = z.get("external_root_R", z.get("placement_R", np.tile(np.eye(3), (len(ids), 2, 1, 1))))[:, h]
                if "external_root_t" in z:
                    t = z["external_root_t"][:, h]
                elif "placement_t" in z:
                    t = np.einsum("tij,tj->ti", A, z["translation"][:, h]) + z["placement_t"][:, h]
                else:
                    t = z["translation"][:, h]
                for start in range(0, len(ids), 32):
                    sl = slice(start, start+32)
                    v, j = run_mano(mano, tensor(R[sl]), tensor(z["betas"][sl, h]), h, tensor(A[sl]), tensor(t[sl]))
                    err_v = max(err_v, float(np.abs(v.cpu().numpy() - z["vertices_camera_m"][sl, h]).max()))
                    err_j = max(err_j, float(np.abs(j.cpu().numpy() - z["joints_camera_m"][sl, h]).max()))
        assert max(err_v, err_j) < 1e-6, (name, err_v, err_j)
        roundtrips[name] = {"vertices_max_error_m": err_v, "joints_max_error_m": err_j}
        motion[name] = motion_summary(z["joints_camera_m"], z["camera_K"], ids, times)
    for name, key in [("legacy", "legacy_baseline"), ("selected", "baseline")]:
        z = np.load(Path(cfg[key]) / "hands.npz")
        mapping = {int(f): i for i, f in enumerate(z["frame_indices"])}
        rows = [mapping[int(f)] for f in ids]
        motion[name] = motion_summary(z["joints_camera_m"][rows], z["camera_K"][rows], ids, times)
    obj = np.load(run / "objects/articulated_initial.npz")
    np.testing.assert_array_equal(obj["source_frame_idx"], ids)
    assert np.isfinite(obj["object_joint_q_rad"][:, :2]).all()
    assert np.isnan(obj["object_joint_q_rad"][:, 2:]).all()
    assert not obj["object_joint_valid"][:, 2:].any()
    assert not obj["object_joint_valid"][obj["folded_visual_prior_used"]].any()
    placement = json.loads((run / "initialization/trusted_report.json").read_text())["frames"]
    refinement = json.loads((run / a.stage / "optimization_log.json").read_text())
    observations = np.load(cfg["observation_masks"])
    masks = observations["masks"]
    maskmap = {int(f): k for k, f in enumerate(observations["frame_indices"])}
    truncated = []
    for f in ids:
        for h, side in enumerate(["left", "right"]):
            mask = masks[maskmap[int(f)], h]
            if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
                truncated.append({"source_frame_idx": int(f), "hand": side})
    expected_pairs = {(int(f), side) for f in ids for side in ["left", "right"]}
    for records in [placement, refinement]:
        assert len(records) == len(expected_pairs)
        assert {(r["source_frame_idx"], r["hand"]) for r in records} == expected_pairs
    comparison = run / f"comparison_{a.stage}"
    validation = json.loads((comparison / "validation.json").read_text())
    assert validation["dense_reconstruction"] and validation["source_frames"] == ids.tolist()
    original = ROOT / "runs/pilot_v1/comparison_refined_trusted/validation.json"
    hashes = dict(validation["baseline_hashes_unchanged"])
    if original.exists():
        previous = json.loads(original.read_text())["baseline_hashes_unchanged"]
        assert previous == hashes
    for filename, digest in hashes.items():
        assert sha256(filename) == digest
    video_times = []
    with av.open(str(comparison / "full_comparison.mp4")) as reader:
        stream = reader.streams.video[0]
        assert stream.average_rate == 30
        assert (stream.width, stream.height) == (1920, 1236)
        for frame in reader.decode(video=0):
            video_times.append(float(frame.pts * frame.time_base))
    assert len(video_times) == len(ids)
    np.testing.assert_allclose(video_times, np.arange(len(ids)) / 30, atol=1e-6, rtol=0)
    for f in ids:
        assert (comparison / f"comparison_{f:06d}.jpg").is_file()
    save_json(run / "evaluation/sequence_validation.json", {
        "status": "passed_completeness_timebase_finite_MANO_and_baseline_integrity_not_quality_gate",
        "source_interval_inclusive": [first, last], "source_frame_count": len(ids),
        "source_timestamp_first_last_s": [float(times[0]), float(times[-1])],
        "source_pts_first_last": [int(tb["source_pts"][0]), int(tb["source_pts"][-1])],
        "source_timestamp_tick_s": source_tick_s,
        "source_step_max_deviation_from_30fps_s": source_step_error_s,
        "video_frames": len(video_times), "video_fps": 30, "video_seconds": len(video_times)/30,
        "pointmap_valid_fraction_min_median_max": np.percentile(pointmap_valid, [0, 50, 100]).tolist(),
        "hand_bbox_sources": dict(Counter(raw["bbox_source"].ravel().tolist())),
        "hand_mask_touches_image_boundary": truncated,
        "mano_roundtrip": roundtrips, "motion": motion,
        "placement_rejected_raw_fallback": [r for r in placement if not r["accepted"]],
        "refinement_gate_skipped_handframes": sum(not r["paper_10mm_gate"] for r in refinement),
        "refinement_image_trust_rollbacks": [
            {"source_frame_idx": r["source_frame_idx"], "hand": r["hand"]}
            for r in refinement if r.get("image_trust_rollback")],
        "folded_visual_prior_frames": ids[obj["folded_visual_prior_used"]].tolist(),
        "frozen_baseline_hashes": hashes, "baseline_promoted": False,
        "temporal_smoothing_applied": False, "joint_temporal_optimization": False,
        "limitations": ["Every hand frame was inferred independently; no keyframe holds or interpolated hand poses.",
            "Object motion still uses sparse 2D fits, PCHIP and an explicit folded-interval visual prior.",
            "Completeness and parameter/mesh consistency do not imply better reconstruction or physical validity."]})
    print("Validated full sequence:", len(ids), "frames,", len(ids)/30, "seconds; baseline unchanged", flush=True)


if __name__ == "__main__":
    main()

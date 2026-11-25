"""Summarize and render matched full-motion thumb-repair experiments."""

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


def summarize(path):
    with np.load(path / "rollout.npz") as data:
        angles = np.rad2deg(data["angle"])
        depth = data["penetration_mm"]
        phase = data["phase"]
        pinch = data["edge_hit"].all(axis=-1)
        early_grasp = pinch & (data["brace_force"] >= .25) & (angles[:, :, 0] > 2)
        early_grasp &= (phase >= 106) & (phase <= 195)
    goal = (abs(angles[-1] - [80., 64.]) <= 5.).all(axis=1)
    sustained_grasp = (early_grasp[2:] & early_grasp[1:-1] & early_grasp[:-2]).any(axis=0)
    right_depth = depth[:, :, 1].max(axis=(-1, -2))
    thumb_depth = depth[:, :, 1, 2, 1]
    return {
        "episodes": len(goal),
        "last_reference_frame_min": float(phase[-1].min()),
        "both_edges_contacted_at_same_step": int(pinch.any(axis=0).sum()),
        "early_pinch_with_left_press_3_samples": int(sustained_grasp.sum()),
        "end_within_5_degrees_both_axes": int(goal.sum()),
        "end_within_5_degrees_and_early_pinch": int((goal & sustained_grasp).sum()),
        "median_final_lower_upper_deg": np.median(angles[-1], axis=0).tolist(),
        "right_global_peak_mm": float(right_depth.max()),
        "right_median_episode_peak_mm": float(np.median(right_depth.max(axis=0))),
        "right_p95_step_depth_mm": float(np.percentile(right_depth, 95)),
        "right_over_2_mm_step_fraction": float((right_depth > 2.).mean()),
        "thumb_tray_median_episode_peak_mm": float(np.median(thumb_depth.max(axis=0))),
        "thumb_tray_over_2_mm_step_fraction": float((thumb_depth > 2.).mean()),
        "both_hands_entire_episode_within_half_mm_and_end_within_5_degrees": int(
            (goal & (depth.max(axis=(0, 2, 3, 4)) <= .5)).sum()),
    }


def video(before, after, output, physics):
    first = cv2.VideoCapture(str(before / "replay.mp4"))
    second = cv2.VideoCapture(str(after / "replay.mp4"))
    nframes = int(first.get(cv2.CAP_PROP_FRAME_COUNT))
    if not nframes or nframes != int(second.get(cv2.CAP_PROP_FRAME_COUNT)):
        raise ValueError("Expected matched replay video lengths")
    datasets = []
    if physics:
        for path in (before, after):
            with np.load(path / "rollout.npz") as data:
                datasets.append(data["penetration_mm"][:, 0, 1])
    with imageio.get_writer(output, fps=30, codec="libx264", quality=8) as writer:
        for index in range(nframes):
            panes = []
            for side, (capture, label) in enumerate(((first, "Before repair"), (second, "After repair"))):
                ok, pane = capture.read()
                if not ok:
                    raise ValueError(f"Failed to decode frame {index}")
                if not physics:
                    pane = pane[:, pane.shape[1] // 2:]
                pane = cv2.copyMakeBorder(pane, 48, 0, 0, 0, cv2.BORDER_CONSTANT, value=(41, 32, 23))
                caption = label
                if physics:
                    depth = datasets[side][index]
                    caption += f"  |  Right-hand depth {depth.max():.1f} mm  |  Thumb/tray {depth[2, 1]:.1f} mm"
                cv2.putText(pane, caption, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .58, (250, 249, 247), 1, cv2.LINE_AA)
                panes.append(pane)
            writer.append_data(cv2.cvtColor(np.hstack(panes), cv2.COLOR_BGR2RGB))
    first.release()
    second.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    metrics = sub.add_parser("metrics")
    metrics.add_argument("output", type=Path)
    metrics.add_argument("runs", nargs="+", type=Path)
    replay = sub.add_parser("video")
    replay.add_argument("before", type=Path)
    replay.add_argument("after", type=Path)
    replay.add_argument("output", type=Path)
    replay.add_argument("--physics", action="store_true")
    args = parser.parse_args()
    if args.command == "metrics":
        report = {path.name: summarize(path) for path in args.runs}
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        video(args.before, args.after, args.output, args.physics)

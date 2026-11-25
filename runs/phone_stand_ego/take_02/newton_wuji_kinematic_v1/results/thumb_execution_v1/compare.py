"""Compare measured Newton rollouts and render a time-aligned video."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


PREVIOUS_COMPARISON = Path(__file__).resolve().parents[1] / "thumb_repair_v1" / "compare.py"
PHASES = (
    ("approach", 37, 129),
    ("acquire", 129, 137),
    ("initial_lift", 137, 155),
    ("policy_transition", 155, 175),
    ("opening", 175, 277),
    ("holding", 277, 333),
    ("withdrawal", 333, 361),
)


def read_rollout(path):
    with np.load(path / "rollout.npz") as data:
        angles = np.rad2deg(data["angle"])
        phase = data["phase"]
        pinch = data["edge_hit"].all(axis=-1)
        braced = data["brace_force"] >= .25
        pad_forces = np.linalg.norm(data["right_force"][:, :, :2], axis=-1)
        right_depths = data["penetration_mm"][:, :, 1]
    return {
        "angles": angles,
        "phase": phase,
        "pinch": pinch,
        "braced": braced,
        "pad_forces": pad_forces,
        "max_depth": right_depths.max(axis=(-1, -2)),
        "index_tray": right_depths[:, :, 2, 0],
        "thumb_tray": right_depths[:, :, 2, 1],
    }


def summarize(path, summarize_previous):
    report = summarize_previous(path)
    data = read_rollout(path)
    phases, angles, pinch = data["phase"], data["angles"], data["pinch"]
    thumb_depth, index_depth = data["thumb_tray"], data["index_tray"]
    final_open = (abs(angles[-1] - [80., 64.]) <= 5.).all(axis=1)
    early_grasp = pinch & data["braced"] & (angles[:, :, 0] > 2)
    early_grasp &= (phases >= 106) & (phases <= 195)
    report["depth_limited_pinch"] = {}
    for threshold in (.5, 1., 1.5, 2., 3.):
        shallow = (thumb_depth <= threshold) & (index_depth <= threshold)
        shallow_lift = early_grasp & shallow
        held = (shallow_lift[2:] & shallow_lift[1:-1] & shallow_lift[:-2]).any(axis=0)
        report["depth_limited_pinch"][str(threshold)] = {
            "at_least_one_edge_pinch": int((pinch & shallow).any(axis=0).sum()),
            "early_pinch_with_left_press_3_samples": int(held.sum()),
            "end_within_5_degrees_and_early_pinch": int((held & final_open).sum()),
        }
    report["phase_thumb_tray_depth_mm"] = {}
    for name, start, stop in PHASES:
        mask = (phases >= start) & (phases < stop)
        samples = thumb_depth[mask]
        if samples.size:
            report["phase_thumb_tray_depth_mm"][name] = {
                "frames": [start, stop],
                "median": float(np.median(samples)),
                "p95": float(np.percentile(samples, 95)),
                "fraction_above_2mm": float((samples > 2.).mean()),
            }
    crossed = thumb_depth > 2.
    crossed_episodes = crossed.any(axis=0)
    first_steps = crossed[:, crossed_episodes].argmax(axis=0)
    first_phases = phases[:, crossed_episodes][first_steps, np.arange(first_steps.size)]
    report["thumb_tray_first_above_2mm"] = {
        "episodes": int(crossed_episodes.sum()),
        "median_time_s": float(np.median(first_steps) / 30.) if first_steps.size else None,
        "median_reference_frame": float(np.median(first_phases)) if first_phases.size else None,
    }
    report["index_thumb_tray_force_n"] = {
        "order": ["index", "thumb"],
        "step_p95": np.percentile(data["pad_forces"], 95, axis=(0, 1)).tolist(),
        "step_p99": np.percentile(data["pad_forces"], 99, axis=(0, 1)).tolist(),
        "global_max": data["pad_forces"].max(axis=(0, 1)).tolist(),
    }
    return report


def annotate(pane, data, label, index, fps):
    pane = cv2.copyMakeBorder(pane, 64, 0, 0, 0, cv2.BORDER_CONSTANT, value=(38, 30, 23))
    thumb, finger = data["thumb_tray"][index, 0], data["index_tray"][index, 0]
    max_depth = data["max_depth"][index, 0]
    if data["pinch"][index, 0]:
        pinch_status = "Edge pinch <= 2 mm" if max(thumb, finger) <= 2. else "Edge pinch > 2 mm"
    else:
        pinch_status = "No edge pinch"
    header = (f"{label}  |  {index / fps:.2f} s  |  frame {data['phase'][index, 0]:.0f}"
              f"  |  {pinch_status}")
    footer = (f"Tray depth: index {finger:.2f} mm, thumb {thumb:.2f} mm"
              f"  |  Right hand max {max_depth:.2f} mm")
    for y, text, scale, color in ((25, header, .6, (250, 248, 245)), (50, footer, .51, (205, 211, 215))):
        cv2.putText(pane, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return pane


def video(before, after, output, labels):
    sources = (before, after)
    datasets = [read_rollout(path) for path in sources]
    captures = [cv2.VideoCapture(str(path / "replay.mp4")) for path in sources]
    try:
        nframes = int(captures[0].get(cv2.CAP_PROP_FRAME_COUNT))
        fps = captures[0].get(cv2.CAP_PROP_FPS)
        if not nframes or not fps or any(
                int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != nframes
                or capture.get(cv2.CAP_PROP_FPS) != fps
                or len(data["phase"]) != nframes
                for capture, data in zip(captures, datasets)):
            raise ValueError("Expected measured replays at the same frame rate and of equal length")
        with imageio.get_writer(output, fps=fps, codec="libx264", quality=8) as writer:
            for index in range(nframes):
                panes = []
                for capture, data, label in zip(captures, datasets, labels):
                    ok, pane = capture.read()
                    if not ok:
                        raise ValueError(f"Failed to decode frame {index} of {label}")
                    panes.append(annotate(pane, data, label, index, fps))
                writer.append_data(cv2.cvtColor(np.hstack(panes), cv2.COLOR_BGR2RGB))
    finally:
        for capture in captures:
            capture.release()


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
    replay.add_argument("--before-label", default="Before execution fix")
    replay.add_argument("--after-label", default="After execution fix")
    args = parser.parse_args()
    if args.command == "metrics":
        spec = spec_from_file_location("thumb_repair_comparison", PREVIOUS_COMPARISON)
        old_comparison = module_from_spec(spec)
        spec.loader.exec_module(old_comparison)
        report = {path.name: summarize(path, old_comparison.summarize) for path in args.runs}
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        video(args.before, args.after, args.output, (args.before_label, args.after_label))

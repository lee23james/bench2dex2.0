"""Chat Completions vision adapter; no simulator or provider SDK imports."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from pathlib import Path

import numpy as np
from PIL import Image


SYSTEM = """You control a simulated bimanual robot in Bench2Dex. Use only the
supplied task, RGB views, joint state/calibration and optional tactile observations.
Joint positions and actions follow joint_names exactly, in radians. Each row is an
absolute active-joint position target held for 0.05 simulation seconds. Return only
a JSON object {"actions": [[...], ...], "note": "brief action description"}.
Return between 1 and max_chunk_steps rows; every row must contain all joints.
Stay within joint_limits and max_delta_rad between consecutive rows (including
from the current qpos to the first row). Observe, move incrementally, then inspect
the next observation and recover if necessary. A note saying success never ends
the episode: the native benchmark determines success. No privileged object poses,
success predicates, demonstration actions or hidden simulator state are available.
Tactile depth is distance along sensor surface normals in meters, NOT measured
force. Its visualization is explicitly normalized; missing tactile is not contact.
"""


class APIPolicy:
    def __init__(self, config: dict, transport=None):
        self.config = dict(config)
        self.with_tactile = config.get("with_tactile", True)
        if not isinstance(self.with_tactile, bool):
            raise ValueError("with_tactile must be a YAML boolean")
        self.max_chunk = int(config.get("max_chunk_steps", 8))
        self.max_delta = float(config.get("max_delta_rad", 0.15))
        self.image_side = int(config.get("image_max_side", 512))
        if self.max_chunk < 1 or not np.isfinite(self.max_delta) or self.max_delta <= 0 or self.image_side < 32:
            raise ValueError("Invalid chunk, delta, or image size configuration")
        self.cameras = list(config.get("camera_names", ["cam_wrist_right", "cam_wrist_left", "cam_stereo_left", "cam_stereo_right"]))
        self.model = os.environ.get(config.get("model_env", "KIMI_MODEL"), "").strip()
        self.base_url = os.environ.get(config.get("base_url_env", "KIMI_BASE_URL"), "").rstrip("/")
        self.key = os.environ.get(config.get("api_key_env", "KIMI_API_KEY"), "")
        self.transport = transport or self._http
        if transport is None and not all((self.model, self.base_url, self.key)):
            raise ValueError("Set the configured model, base URL and API key environment variables first")
        if transport is None and any(value.startswith("FILL_") for value in (self.model, self.base_url, self.key)):
            raise ValueError("Replace the API placeholders before running")
        parsed = urlsplit(self.base_url)
        if transport is None and (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError("API base URL must not contain credentials, query or fragment")
        if transport is None and not self.base_url.startswith(("https://", "http://localhost", "http://127.0.0.1")):
            raise ValueError("Use HTTPS for external API endpoints")
        self.skill = ""
        if config.get("skill_path"):
            self.skill = Path(config["skill_path"]).read_text(encoding="utf-8")
        self.skill_sha256 = hashlib.sha256(self.skill.encode()).hexdigest()
        self.trace = Path(config.get("trace_dir", "outputs/api_vlm/traces"))
        self.trace.mkdir(parents=True, exist_ok=True)
        self.episode = 0
        self.query = 0
        self.history = []

    def reset_model(self):
        self.episode += 1
        self.query = 0
        self.history.clear()

    def _http(self, payload):
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload, allow_nan=False).encode(),
            headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(self.config.get("timeout_s", 120))) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            # Do not log HTTP bodies: a gateway can echo credentials in errors.
            raise RuntimeError(f"Model API HTTP {exc.code}; inspect provider console") from None

    def _image(self, array, stem, *, tactile=False):
        array = np.asarray(array)
        if tactile:
            if array.ndim != 2:
                raise ValueError("Tactile arrays must be 2-D")
            maximum = float(self.config.get("tactile_max_distance_m", 0.015))
            finite = np.isfinite(array)
            pixels = np.where(finite, np.clip(array / maximum, 0, 1), 1)
            array = np.repeat((pixels * 255).astype(np.uint8)[..., None], 3, axis=-1)
        if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
            raise ValueError("RGB images must be uint8 HWC RGB")
        image = Image.fromarray(array)
        image.thumbnail((self.image_side, self.image_side))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        raw = buffer.getvalue()
        path = self.trace / f"ep{self.episode:04d}_q{self.query:05d}_{stem}.jpg"
        path.write_bytes(raw)
        return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(raw).decode()}}, {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "width": image.width, "height": image.height}

    def get_action(self, observation):
        if self.query >= int(self.config.get("max_queries", 200)):
            raise RuntimeError("Declared API query budget exhausted")
        # Explicit allowlist prevents success metrics / poses from leaking to API.
        robot = observation["robot_state"]
        qpos = np.asarray(robot["qpos"], dtype=np.float64)
        limits = np.asarray(robot["joint_limits"], dtype=np.float64)
        names = list(robot["joint_names"])
        if qpos.ndim != 1 or len(names) != len(qpos) or limits.shape != (len(qpos), 2):
            raise ValueError("Robot state dimensions or joint order are invalid")
        if not np.isfinite(qpos).all() or not np.isfinite(limits).all() or np.any(limits[:, 0] > limits[:, 1]):
            raise ValueError("Robot state/limits must be finite and ordered")
        self.query += 1
        state = {
            "task": observation.get("language", ""),
            "robot_key": robot.get("robot_key"), "joint_names": names,
            "qpos": qpos.tolist(), "joint_limits": limits.tolist(),
            "joint_limits_source": robot.get("joint_limits_source"),
            "control_dt_s": 0.05, "max_chunk_steps": self.max_chunk,
            "max_delta_rad": self.max_delta, "recent_actions": self.history[-3:],
        }
        content, images = [], []
        for index, name in enumerate(self.cameras):
            camera = observation["observation"].get(name)
            if not camera or camera.get("rgb") is None:
                raise ValueError(f"Missing required RGB camera: {name}")
            image, record = self._image(camera["rgb"], f"rgb{index}")
            calibration = dict(camera.get("calibration", {}))
            calibration["native_image_size_wh"] = [camera["rgb"].shape[1], camera["rgb"].shape[0]]
            calibration["encoded_image_size_wh"] = [record["width"], record["height"]]
            calibration["intrinsic_pixel_reference"] = "native_image_size_wh (scale x/y for encoded image)"
            content.append({"type": "text", "text": "RGB " + name + ": " + json.dumps(calibration)})
            content.append(image)
            images.append(record)
        if self.with_tactile:
            tactile = observation.get("tactile")
            if not isinstance(tactile, dict) or not tactile:
                raise ValueError("with_tactile requires real TacMap observations; refusing silent RGB-only fallback")
            state["tactile"] = []
            for index, (site, array) in enumerate(sorted(tactile.items())):
                array = np.asarray(array)
                finite = array[np.isfinite(array)]
                if not finite.size:
                    raise ValueError(f"Tactile site {site} contains no finite readings")
                state["tactile"].append({"site": site, "shape": list(array.shape), "min_distance_m": float(finite.min()), "mean_distance_m": float(finite.mean())})
                content.append({"type": "text", "text": f"TacMap {site}: black=0m, white={self.config.get('tactile_max_distance_m', 0.015)}m; normalized distance, not force"})
                image, record = self._image(array, f"tactile{index}", tactile=True)
                content.append(image)
                images.append(record)
        content.insert(0, {"type": "text", "text": json.dumps(state, allow_nan=False)})
        payload = dict(self.config.get("api_parameters", {}))
        if set(payload) & {"messages", "model", "stream"}:
            raise ValueError("api_parameters may not override messages, model or stream")
        payload.update(model=self.model, stream=False, messages=[
            {"role": "system", "content": SYSTEM + "\nFrozen guidance:\n" + self.skill},
            {"role": "user", "content": content},
        ])
        started = time.monotonic()
        log = {"model": self.model, "episode": self.episode, "query": self.query, "with_tactile": self.with_tactile,
               "skill_sha256": self.skill_sha256, "state": state, "images": images, "api_parameters": self.config.get("api_parameters", {})}
        try:
            response = self.transport(payload)
            log["response"] = response
            message = response["choices"][0]["message"]
            text = message.get("content")
            if not isinstance(text, str):
                raise ValueError("Expected a JSON text completion")
            text = text.strip()
            if text.startswith("```json") and text.endswith("```"):
                text = text[7:-3].strip()
            elif text.startswith("```") and text.endswith("```"):
                text = text[3:-3].strip()
            decoded = json.loads(text)
            actions = np.asarray(decoded["actions"], dtype=np.float64)
            if actions.ndim != 2 or actions.shape[1] != qpos.size or not 1 <= len(actions) <= self.max_chunk:
                raise ValueError("Invalid action chunk shape/length")
            if not np.isfinite(actions).all():
                raise ValueError("Non-finite model action")
            if np.any(actions < limits[:, 0] - 1e-6) or np.any(actions > limits[:, 1] + 1e-6):
                raise ValueError("Model action exceeds joint limits")
            if np.max(np.abs(np.diff(np.vstack((qpos, actions)), axis=0))) > self.max_delta + 1e-6:
                raise ValueError("Model action exceeds declared per-tick delta")
            self.history.append({"last_target": actions[-1].tolist(), "note": str(decoded.get("note", ""))[:500]})
            return actions.astype(np.float32)
        except Exception as exc:
            log["error_type"] = type(exc).__name__
            raise
        finally:
            log["latency_s"] = time.monotonic() - started
            with (self.trace / "queries.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(log, ensure_ascii=False, allow_nan=False) + "\n")


def get_model(args):
    return APIPolicy(args)

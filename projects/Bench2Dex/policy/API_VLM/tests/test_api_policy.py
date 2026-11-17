"""Offline tests of modality isolation, API contract and native launch planning."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from policy.API_VLM.deploy_policy import APIPolicy
from policy.API_VLM.launch import ROOT, build_plan
from policy.API_VLM.observations import enrich_observation


def observation():
    return {
        "language": "Move the bowl",
        "robot_state": {"joint_names": ["left", "right"], "qpos": [0, 0], "joint_limits": [[-1, 1], [-1, 1]]},
        "observation": {"view": {"rgb": np.zeros((64, 64, 3), dtype=np.uint8)}},
        "tactile": {"left_finger": np.zeros((8, 8), dtype=np.float32)},
        "success": True, "object_poses": {"secret": [1, 2, 3]},
    }


def policy(tmp_path, *, tactile=True, content=None, captured=None):
    def transport(payload):
        if captured is not None:
            captured.append(payload)
        return {"choices": [{"message": {"content": content or '{"actions": [[0.05, -0.05]], "note": "move"}'}}], "usage": {"total_tokens": 42}}
    return APIPolicy({"with_tactile": tactile, "camera_names": ["view"], "trace_dir": str(tmp_path)}, transport=transport)


def test_tactile_ablation_and_privileged_state_filter(tmp_path):
    for enabled in (False, True):
        captured = []
        model = policy(tmp_path / str(enabled), tactile=enabled, captured=captured)
        actions = model.get_action(observation())
        assert actions.shape == (1, 2)
        content = captured[0]["messages"][1]["content"]
        state = json.loads(content[0]["text"])
        assert ("tactile" in state) == enabled
        assert sum(c["type"] == "image_url" for c in content) == (2 if enabled else 1)
        assert "object_poses" not in state and "success" not in state
        log = json.loads((tmp_path / str(enabled) / "queries.jsonl").read_text())
        assert log["response"]["usage"]["total_tokens"] == 42
        assert all(Path(img["path"]).exists() for img in log["images"])


@pytest.mark.parametrize("content", [
    '{"actions": [[0]]}', '{"actions": [[2,0]]}',
    '{"actions": [[0.2,0]]}', '{"actions": [[NaN,0]]}',
    '{"actions": []}', 'not JSON',
])
def test_reject_invalid_actions(tmp_path, content):
    with pytest.raises((ValueError, KeyError)):
        policy(tmp_path, content=content).get_action(observation())


def test_tactile_missing_is_fatal_and_rgb_ignores_it(tmp_path):
    obs = observation()
    del obs["tactile"]
    with pytest.raises(ValueError, match="real TacMap"):
        policy(tmp_path / "with").get_action(obs)
    assert policy(tmp_path / "without", tactile=False).get_action(obs).shape == (1, 2)


def test_episode_reset_and_query_budget(tmp_path):
    model = policy(tmp_path)
    model.config["max_queries"] = 1
    model.get_action(observation())
    with pytest.raises(RuntimeError, match="budget"):
        model.get_action(observation())
    model.reset_model()
    assert not model.history and model.query == 0 and model.episode == 1
    model.get_action(observation())


def test_robot_order_and_no_legacy_black_fallback():
    robot = SimpleNamespace(data=SimpleNamespace(joint_names=["a", "mimic", "b"], joint_pos=np.array([[0.1, 0.2, 0.3]])))
    active = SimpleNamespace(active_indices=np.array([0, 2]))
    limits = {"soft": (np.array([-1, -2, -3]), np.array([1, 2, 3])), "soft_source": "soft"}
    frame = SimpleNamespace(rgb=np.zeros((32, 32, 3), dtype=np.uint8))
    obs = enrich_observation({}, {"real": frame, "missing": None}, robot, active, limits, "robot")
    assert obs["robot_state"]["joint_names"] == ["a", "b"]
    np.testing.assert_allclose(obs["robot_state"]["qpos"], [0.1, 0.3])
    assert list(obs["observation"]) == ["real"]


def test_four_cells_share_protocol_and_have_correct_sensor_flags(tmp_path):
    plans = []
    for name in ("kimi31_tactile", "kimi31_rgb", "astra_tactile", "astra_rgb"):
        cfg = yaml.safe_load((ROOT / f"policy/API_VLM/configs/{name}.yaml").read_text())
        _, cmd, plan = build_plan(cfg, "06_fruit_bowl_loading", tmp_path / name)
        assert ("--enable-tactile" in cmd) == cfg["with_tactile"]
        assert "--api-observations" in cmd
        plans.append(plan)
    assert all(p == plans[0] for p in plans)
    assert plans[0]["policy_steps"] == 640


def test_http_contract_and_remote_session(tmp_path, monkeypatch):
    from io import BytesIO
    from script.policy_sessions import load_policy_session
    monkeypatch.setenv("KIMI_MODEL", "test-vision-model")
    monkeypatch.setenv("KIMI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("KIMI_API_KEY", "fake-test-key")
    seen = []

    def urlopen(request, timeout):
        assert request.full_url == "https://example.invalid/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer fake-test-key"
        payload = json.loads(request.data)
        assert payload["model"] == "test-vision-model" and not payload["stream"]
        seen.append(payload)
        return BytesIO(json.dumps({"choices": [{"message": {"content": '{"actions": [[0.01,0.01]]}'}}]}).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    session = load_policy_session("API_VLM", {"with_tactile": True, "camera_names": ["view"], "trace_dir": str(tmp_path)})
    session.reset("test", seed=1)
    chunk = session.get_action_chunk(observation())
    assert len(chunk) == 1 and chunk[0].shape == (2,)
    assert len(seen) == 1
    log = (tmp_path / "queries.jsonl").read_text()
    assert "fake-test-key" not in log


def test_suite_requires_all_tasks_before_reporting_score():
    from policy.API_VLM.suite import aggregate, release_tasks
    tasks = release_tasks()
    assert len(tasks) == 26
    rows = {"a": [{"success": True, "terminated_reason": "stable_success"}]}
    assert aggregate(rows, ["a", "b"], 1)["macro_success_rate"] is None
    rows["b"] = [{"success": False, "terminated_reason": "max_steps"}]
    assert aggregate(rows, ["a", "b"], 1)["macro_success_rate"] == 0.5

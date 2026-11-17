"""Check the extracted task against v1's real success evaluator without Isaac."""
import importlib.util
from pathlib import Path
import sys
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = Path("/home/guagua/Bench2Dex")
spec = importlib.util.spec_from_file_location("pilot", ROOT / "experiments/microwave_open/pilot.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
sys.path.insert(0, str(REPO))
from success.condition_evaluator import evaluate_conditions


class PilotTaskTests(unittest.TestCase):
    def setUp(self):
        self.source = yaml.safe_load((REPO / "scenes/44_microwave_bowl_loading.yaml").read_text())
        self.task = pilot.make_task(self.source, Path("/tmp/pilot-assets"))

    def test_closed_reset_cannot_satisfy_success(self):
        initial = self.task["objects"][0]["joint_pos"]["joint_0"]
        states = {pilot.OBJECT_ID: {"qpos": {"joint_0": initial}}}
        self.assertFalse(evaluate_conditions(self.task["success_conditions"], states, {}))
        states[pilot.OBJECT_ID]["qpos"]["joint_0"] = 0.3
        self.assertTrue(evaluate_conditions(self.task["success_conditions"], states, {}))

    def test_extract_does_not_mutate_original_or_keep_other_task_goals(self):
        self.assertEqual(len(self.source["objects"]), 4)
        self.assertEqual(self.source["assets"]["a104_microwave"]["spawn"]["joint_pos"]["joint_0"], 0.1)
        self.assertEqual([o["id"] for o in self.task["objects"]], [pilot.OBJECT_ID])
        self.assertEqual([s["id"] for s in self.task["metrics"]["stages"]], ["open_door"])
        asset = self.task["assets"]["a104_microwave"]
        self.assertTrue(asset["spawn"]["articulation_props"]["fix_root_link"])
        self.assertEqual(asset["spawn"]["actuators"]["door"]["stiffness"], 0)

    def test_dwell_requires_continuous_opening(self):
        condition = {"type": "hold_duration", "seconds": 0.5,
                     "condition": self.task["success_conditions"][0]}
        states = {pilot.OBJECT_ID: {"qpos": {"joint_0": 0.3}}}
        ctx = {"dt": 0.1}
        for _ in range(4):
            self.assertFalse(evaluate_conditions([condition], states, ctx))
        states[pilot.OBJECT_ID]["qpos"]["joint_0"] = 0
        self.assertFalse(evaluate_conditions([condition], states, ctx))
        states[pilot.OBJECT_ID]["qpos"]["joint_0"] = 0.3
        for _ in range(4):
            self.assertFalse(evaluate_conditions([condition], states, ctx))
        self.assertTrue(evaluate_conditions([condition], states, ctx))


if __name__ == "__main__":
    unittest.main()

"""Geometric contract tests independent of the side-video reconstruction.

Run: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bench2dex2.assemble import assemble, lift_hand, wrist_pose


def synthetic_hand():
    """A nonplanar, metric 21-point hand; no source trajectory is used."""
    return np.asarray([
        [0.000, 0.000, 0.000],
        [-0.025, 0.018, 0.005], [-0.042, 0.032, 0.012],
        [-0.054, 0.047, 0.022], [-0.062, 0.059, 0.034],
        [-0.025, 0.055, 0.000], [-0.028, 0.085, 0.004],
        [-0.030, 0.106, 0.013], [-0.031, 0.121, 0.026],
        [0.000, 0.062, 0.002], [0.001, 0.097, 0.008],
        [0.002, 0.122, 0.020], [0.003, 0.140, 0.036],
        [0.022, 0.056, 0.004], [0.028, 0.087, 0.011],
        [0.032, 0.109, 0.024], [0.035, 0.124, 0.040],
        [0.041, 0.044, 0.005], [0.051, 0.066, 0.016],
        [0.056, 0.081, 0.031], [0.058, 0.091, 0.047],
    ], dtype=np.float64)


class GeometryContractTests(unittest.TestCase):
    def setUp(self):
        self.local = synthetic_hand()
        self.K = np.asarray([[850.0, 0.0, 480.0], [0.0, 810.0, 270.0], [0.0, 0.0, 1.0]])
        self.R_camera_hand = Rotation.from_euler("xyz", [0.27, -0.34, 0.13]).as_matrix()
        self.t_camera_hand = np.asarray([0.065, -0.045, 0.72])
        self.camera = self.local @ self.R_camera_hand.T + self.t_camera_hand
        camera_h = self.camera @ self.K.T
        self.image = camera_h[:, :2] / camera_h[:, 2:]
        self.T_camera_world = np.eye(4)
        self.T_camera_world[:3, :3] = Rotation.from_euler("xyz", [0.42, -0.71, 0.26]).as_matrix()
        self.T_camera_world[:3, 3] = [0.23, -0.16, 0.39]
        # Compute expected world coordinates via an independent homogeneous inverse.
        homogeneous = np.column_stack([self.camera, np.ones(len(self.camera))])
        self.world = (np.linalg.inv(self.T_camera_world) @ homogeneous.T).T[:, :3]

    def test_lift_recovers_camera_and_nonidentity_world_coordinates(self):
        fit = lift_hand(self.local, self.image, self.K, self.T_camera_world)
        self.assertIsNotNone(fit)
        world, camera, error = fit
        np.testing.assert_allclose(camera, self.camera, atol=1e-7)
        np.testing.assert_allclose(world, self.world, atol=1e-7)
        self.assertLess(error, 1e-5)
        # Both rotation and translation are essential to this check.
        self.assertGreater(np.linalg.norm(camera - world), 0.1)

    def test_lift_rejects_nonfinite_and_degenerate_input(self):
        local_nan = self.local.copy()
        local_nan[8, 2] = np.nan
        self.assertIsNone(lift_hand(local_nan, self.image, self.K, self.T_camera_world))
        self.assertTrue(np.isnan(local_nan[8, 2]), "Input must not be repaired in place")
        image_inf = self.image.copy()
        image_inf[3, 0] = np.inf
        self.assertIsNone(lift_hand(self.local, image_inf, self.K, self.T_camera_world))
        collinear = np.column_stack([np.linspace(0, 0.1, 21), np.zeros((21, 2))])
        self.assertIsNone(lift_hand(collinear, self.image, self.K, self.T_camera_world))

    def test_lift_rejects_poor_reprojection(self):
        inconsistent = self.image.copy()
        inconsistent[8] += [150.0, -120.0]
        fit = lift_hand(self.local, inconsistent, self.K, self.T_camera_world, max_error_px=0.1)
        self.assertIsNone(fit)

    def test_wrist_frame_is_orthonormal_and_uses_documented_palm_axes(self):
        pose = wrist_pose(self.world.copy())
        self.assertEqual(pose.shape, (7,))
        np.testing.assert_allclose(pose[:3], self.world[0], atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(pose[3:])), 1.0, places=12)
        R = Rotation.from_quat(pose[3:]).as_matrix()
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=12)
        expected_x = self.world[17] - self.world[5]
        expected_x /= np.linalg.norm(expected_x)
        expected_y = self.world[9] - self.world[0]
        expected_y -= expected_x * np.dot(expected_x, expected_y)
        expected_y /= np.linalg.norm(expected_y)
        np.testing.assert_allclose(R[:, 0], expected_x, atol=1e-12)
        np.testing.assert_allclose(R[:, 1], expected_y, atol=1e-12)
        np.testing.assert_allclose(R[:, 2], np.cross(expected_x, expected_y), atol=1e-12)

    def test_assembly_preserves_missing_slots_as_nan(self):
        """A reported detection with bad geometry must not become a valid hand."""
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            local = np.tile(self.local, (3, 2, 1, 1))
            image = np.tile(self.image, (3, 2, 1, 1))
            local[1, 0, 8, 2] = np.nan
            detected = np.asarray([[True, True], [True, True], [False, False]])
            times = 4.5 + np.arange(3) / 30.0
            hands = directory / "hands.npz"
            objects = directory / "object.npz"
            output = directory / "reference.npz"
            np.savez(hands, timestamp_s=times, local_xyz_m=local, image_xy_px=image,
                     detected=detected, handedness_score=np.full((3, 2), 0.9))
            np.savez(objects, timestamp_s=times, camera_K=self.K,
                     camera_T_world=np.tile(self.T_camera_world, (3, 1, 1)),
                     object_joint_q_rad=np.zeros((3, 4)),
                     base_pose_world=np.tile([0, 0, 0, 0, 0, 0, 1], (3, 1)),
                     valid=np.ones(3, dtype=bool), inferred=np.zeros(3, dtype=bool),
                     reprojection_error_px=np.zeros(3))
            video, asset = directory / "video.bin", directory / "asset.bin"
            video.write_bytes(b"synthetic video provenance")
            asset.write_bytes(b"synthetic asset provenance")
            assemble(hands, objects, output, video, asset)
            with np.load(output) as reference:
                expected_valid = np.asarray([[True, True], [False, True], [False, False]])
                np.testing.assert_array_equal(reference["hand_valid"], expected_valid)
                for name in ("hand_keypoints_world_m", "hand_keypoints_camera_m", "wrist_pose_world"):
                    self.assertTrue(np.isnan(reference[name][~expected_valid]).all(), name)
                    self.assertTrue(np.isfinite(reference[name][expected_valid]).all(), name)
                np.testing.assert_allclose(reference["hand_keypoints_world_m"][0, 0], self.world, atol=1e-7)
                self.assertTrue(np.isnan(reference["hand_keypoints_local_m"][1, 0, 8, 2]))
            report = json.loads(output.with_suffix(".json").read_text())
            self.assertFalse(report["accepted_for_retargeting"])
            self.assertFalse(report["robot_executable"])

    def _assemble_valid_geometry(self, local, duplicate_counts=None):
        """Assemble synthetic observations from supplied local shapes."""
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            times = 4.5 + np.arange(len(local)) / 30.0
            camera = local @ self.R_camera_hand.T + self.t_camera_hand
            projected = camera @ self.K.T
            image = projected[..., :2] / projected[..., 2:]
            hands, objects = directory / "hands.npz", directory / "object.npz"
            hand_data = dict(timestamp_s=times, local_xyz_m=local, image_xy_px=image,
                             detected=np.ones((len(local), 2), dtype=bool),
                             handedness_score=np.full((len(local), 2), 0.99))
            if duplicate_counts is not None:
                hand_data["duplicate_label_count"] = duplicate_counts
            np.savez(hands, **hand_data)
            np.savez(objects, timestamp_s=times, camera_K=self.K,
                     camera_T_world=np.tile(self.T_camera_world, (len(local), 1, 1)),
                     object_joint_q_rad=np.zeros((len(local), 4)),
                     base_pose_world=np.tile([0, 0, 0, 0, 0, 0, 1], (len(local), 1)),
                     valid=np.ones(len(local), dtype=bool),
                     inferred=np.zeros(len(local), dtype=bool),
                     reprojection_error_px=np.zeros(len(local)))
            video, asset = directory / "video.bin", directory / "asset.bin"
            video.write_bytes(b"synthetic video")
            asset.write_bytes(b"synthetic asset")
            output = directory / "reference.npz"
            report = assemble(hands, objects, output, video, asset)
            with np.load(output) as archive:
                return {name: archive[name].copy() for name in archive.files}, report

    def test_degenerate_palm_axes_invalidate_only_affected_slot(self):
        local = np.tile(self.local, (3, 2, 1, 1))
        local[0, 0, 17] = local[0, 0, 5]
        local[1, 0, 9] = local[1, 0, 0] + local[1, 0, 17] - local[1, 0, 5]
        for frame in (0, 1):
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                wrist_pose(local[frame, 0])
        reference, _ = self._assemble_valid_geometry(local)
        np.testing.assert_array_equal(reference["hand_valid"], [[False, True], [False, True], [True, True]])
        self.assertTrue(np.isnan(reference["wrist_pose_world"][:2, 0]).all())
        self.assertTrue(np.isnan(reference["hand_keypoints_world_m"][:2, 0]).all())
        self.assertTrue(np.isfinite(reference["wrist_pose_world"][:, 1]).all())

    def test_duplicate_handedness_rejects_both_slots_despite_valid_geometry(self):
        local = np.tile(self.local, (3, 2, 1, 1))
        reference, report = self._assemble_valid_geometry(local, np.asarray([0, 1, 0]))
        np.testing.assert_array_equal(reference["hand_valid"], [[True, True], [False, False], [True, True]])
        np.testing.assert_array_equal(reference["hand_identity_ambiguous"], [False, True, False])
        self.assertTrue(reference["hand_detected"][1].all(), "Keep original detections for audit")
        for name in ("hand_keypoints_world_m", "hand_keypoints_camera_m", "wrist_pose_world", "hand_reprojection_error_px"):
            self.assertTrue(np.isnan(reference[name][1]).all(), name)
        self.assertTrue(np.isfinite(reference["hand_keypoints_local_m"][1]).all(), "Keep raw local observations")
        self.assertEqual(report["identity_ambiguous_frames_rejected"], 1)


if __name__ == "__main__":
    unittest.main()

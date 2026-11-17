"""Check actual dense MoGe output against integer-centered source pixels."""
from pathlib import Path
import unittest
import numpy as np


class DenseProjectionTest(unittest.TestCase):
    def test_camera_point_map_projects_to_source_integer_pixel_centers(self):
        path = Path(__file__).resolve().parents[1] / "runs/reconstruction_components/depth/frame_000270.npz"
        if not path.is_file():
            self.skipTest("Actual inference artifact is not present")
        with np.load(path) as data:
            points = data["points_camera_m"][::17, ::17]
            valid = data["mask"][::17, ::17]
            h, w = data["depth_m"].shape
            # MoGe's normalized coordinates are pixel-center (x+.5)/W.
            # OpenCV integer-centered pixels need the half-pixel adjustment.
            expected_K = np.diag([w, h, 1.0]) @ data["intrinsics_normalized"]
            expected_K[:2, 2] -= 0.5
            np.testing.assert_allclose(data["intrinsics_opencv_px"], expected_K, atol=1e-4)
            homogeneous = points @ data["intrinsics_opencv_px"].T
            projected = homogeneous[..., :2] / homogeneous[..., 2:]
            yy, xx = np.mgrid[:h:17, :w:17]
            expected_pixels = np.stack([xx, yy], axis=-1)
            self.assertGreater(int(valid.sum()), 100)
            np.testing.assert_allclose(projected[valid], expected_pixels[valid], atol=1e-3, rtol=0)


if __name__ == "__main__":
    unittest.main()

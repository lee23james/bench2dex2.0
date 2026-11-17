import numpy as np
import pytest
from omnihoi_recon.sequence import motion_summary, validate_timebase


def test_motion_summary_static_and_translation():
    ids = np.arange(80, 85)
    timestamps = ids / 30
    joints = np.zeros((5, 2, 21, 3))
    joints[..., 2] = 1
    K = np.diag([100., 100., 1.])
    static = motion_summary(joints, K, ids, timestamps)
    assert static["camera_joint_step_mm_p50_p95_max"] == [0., 0., 0.]
    joints[..., 0] = np.arange(5)[:, None, None] * .01
    translated = motion_summary(joints, np.repeat(K[None], 5, axis=0), ids, timestamps)
    np.testing.assert_allclose(translated["camera_joint_step_mm_p50_p95_max"], 10.)
    np.testing.assert_allclose(translated["projected_joint_step_px_p50_p95_max"], 1.)
    np.testing.assert_allclose(translated["root_relative_joint_second_difference_mm_p50_p95_max"], 0.)


@pytest.mark.parametrize("ids,times", [([80, 82, 83], [0, 1, 2]),
                                        ([80, 80, 81], [0, 1, 2]),
                                        ([80, 81, 82], [0, 0, 1]),
                                        ([80, 81, 82], [0, np.nan, 2])])
def test_invalid_source_timebase(ids, times):
    with pytest.raises(ValueError):
        validate_timebase(ids, times)


def test_motion_summary_rejects_invalid_depth():
    with pytest.raises(ValueError, match="depth"):
        motion_summary(np.zeros((3, 2, 21, 3)), np.eye(3), np.arange(3), np.arange(3)/30)

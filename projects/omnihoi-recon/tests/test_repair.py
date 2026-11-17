import numpy as np
import trimesh
from omnihoi_recon.repair import repair_crossings, crossing_state


def test_odd_thin_plate_repair_and_budget_rollback():
    obj = trimesh.creation.box(extents=[.2, .2, .002])
    obj.apply_translation([0, 0, 1])
    joints = np.zeros((21, 3))
    joints[0, 2] = .99
    for f in range(5):
        joints[1+4*f:5+4*f, 2] = [ .994, .995, .998, 1.0002 ]
        joints[1+4*f:5+4*f, 0] = .002 * f
    def geometry(p):
        j = np.broadcast_to(joints, (len(p), 21, 3)).copy()
        j[..., 2] += p[:, :1]
        return j.copy(), j
    K = np.array([[700, 0, 480], [0, 700, 270], [0, 0, 1.]])
    assert len(crossing_state(obj, joints)) == 5
    p, log = repair_crossings([0.], geometry, obj, K, cycle_limit=.005)
    assert log["status"] == "repaired"
    assert not crossing_state(obj, geometry(p[None])[1][0])
    p, log = repair_crossings([0.], geometry, obj, K, cycle_limit=.0001)
    assert log["status"].endswith("rollback")
    np.testing.assert_allclose(p, [0.])

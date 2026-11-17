import numpy as np
import trimesh
from omnihoi_recon.geometry import similarity, bone_crossings, project


def test_similarity_recovers_proper_transform():
    from scipy.spatial.transform import Rotation
    x = np.random.default_rng(7).normal(size=(200, 3))
    R = Rotation.from_rotvec([.2, .3, -.1]).as_matrix()
    y = 2.1 * x @ R.T + [.2, .3, .4]
    s, T, residual, _ = similarity(x, y)
    np.testing.assert_allclose(s, 2.1, atol=1e-10)
    np.testing.assert_allclose(T[:3, :3], R, atol=1e-10)
    assert residual.max() < 1e-10
    assert np.linalg.det(T[:3, :3]) > .999


def test_thin_plate_even_crossing_is_not_missed():
    m = trimesh.creation.box(extents=[.2, .2, .002])
    j = np.zeros((21, 3))
    j[0] = [0, 0, -.02]
    for f in range(5):
        j[1 + 4*f:5 + 4*f] = [[0, 0, -.01], [0, 0, .01], [0, 0, .02], [0, 0, .03]]
    crossing = bone_crossings(m, j)
    assert all(r["crossings"] == 2 for r in crossing)
    assert all(r["entry_to_tip_m"] > .03 for r in crossing)


def test_opencv_project_units():
    K = np.array([[100., 0, 20], [0, 100., 10], [0, 0, 1.]])
    np.testing.assert_allclose(project([[.1, .2, 1.]], K), [[30, 30]])

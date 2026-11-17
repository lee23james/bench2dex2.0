"""Optional actual-model integration tests; licensed assets remain local."""
import numpy as np
import pytest
import torch
from omnihoi_recon.common import ROOT
from omnihoi_recon.mano import load_mano, run_mano


@pytest.mark.parametrize("run_name", ["pilot_v1", "continuous_v1", "adaptive_contact_v2_sam3_control"])
def test_saved_parameters_reproduce_fresh_and_refined_meshes(run_name):
    run = ROOT / "runs" / run_name
    rawpath = run / "initialization/wilor_raw.npz"
    if not rawpath.exists():
        pytest.skip("Requires local fresh inference and licensed MANO")
    mano = load_mano()
    tensor = lambda x: torch.tensor(x, dtype=torch.float32, device="cuda")
    raw = np.load(rawpath)
    variants = [("raw", raw)]
    for name in ["dense", "trusted", "coarse", "adaptive"]:
        path = run / f"refined_{name}/hands.npz"
        if path.exists():
            variants.append((name, np.load(path)))
    with torch.no_grad():
        for name, z in variants:
            for h in range(2):
                R = z["mano_rotmat"][:, h] if "mano_rotmat" in z else np.concatenate([z["global_orient"][:, h], z["hand_pose"][:, h]], axis=1)
                A = z["external_root_R"][:, h] if "external_root_R" in z else np.repeat(np.eye(3)[None], len(R), axis=0)
                t = z["external_root_t"][:, h] if "external_root_t" in z else z["translation"][:, h]
                v, j = run_mano(mano, tensor(R), tensor(z["betas"][:, h]), h, tensor(A), tensor(t))
                np.testing.assert_allclose(v.cpu(), z["vertices_camera_m"][:, h], atol=1e-6, err_msg=name)
                np.testing.assert_allclose(j.cpu(), z["joints_camera_m"][:, h], atol=1e-6, err_msg=name)

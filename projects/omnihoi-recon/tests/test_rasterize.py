import numpy as np
import torch
from omnihoi_recon.rasterize import Rasterizer


def test_camera_pixel_centers_barycentric_and_gradients():
    v = torch.tensor([[-.1, -.1, 1], [.1, -.1, 1], [0, .1, 1.]], device="cuda", requires_grad=True)
    f = torch.tensor([[0, 1, 2]], device="cuda", dtype=torch.int32)
    K = torch.tensor([[200., 0, 64], [0, 200., 48], [0, 0, 1.]], device="cuda")
    r = Rasterizer(96, 128)(v, f, K, antialias=True)
    center = r["points"][0, 48, 64]
    np.testing.assert_allclose(center.detach().cpu().numpy(), [0, 0, 1], atol=1e-6)
    b = r["barycentric"][0, 48, 64]
    np.testing.assert_allclose((b[:, None] * v).sum(0).detach().cpu(), center.detach().cpu(), atol=1e-6)
    (center[2] + .01 * r["silhouette"].sum()).backward()
    assert torch.isfinite(v.grad).all() and v.grad.abs().sum() > 0

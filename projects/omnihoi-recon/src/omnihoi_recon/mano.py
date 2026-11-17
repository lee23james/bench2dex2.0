"""Recreate exactly the MANO buffers that the official WiLoR checkpoint uses."""
import inspect
import sys
import numpy as np
import torch
from .common import ROOT, config


def load_mano(device="cuda"):
    for name, value in [("bool", bool), ("int", int), ("float", float), ("complex", complex),
                        ("object", object), ("str", str), ("unicode", str)]:
        if name not in np.__dict__:
            setattr(np, name, value)
    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec
    sys.path.insert(0, str(ROOT / "third_party/WiLoR"))
    from wilor.models.mano_wrapper import MANO
    from wilor.configs import get_config
    c = config()
    wc = get_config(c["wilor_config"], update_cachedir=False)
    kwargs = {k.lower(): v for k, v in dict(wc.MANO).items()}
    kwargs.update(model_path=c["mano_path"], data_dir=str(ROOT / "third_party/WiLoR/mano_data"),
                  mean_params=str(ROOT / "third_party/WiLoR/mano_data/mano_mean_params.npz"))
    mano = MANO(**kwargs)
    state = torch.load(c["wilor_checkpoint"], map_location="cpu", weights_only=False)["state_dict"]
    ms = {k[len("mano."):]: v for k, v in state.items() if k.startswith("mano.")}
    mano.load_state_dict(ms, strict=True)
    return mano.eval().to(device)


def run_mano(mano, rotation_matrices, betas, side, placement_R, placement_t):
    """Canonical-right MANO parameters; left mirror is explicit BEFORE placement."""
    result = mano(global_orient=rotation_matrices[:, :1], hand_pose=rotation_matrices[:, 1:],
                  betas=betas, pose2rot=False)
    mirror = torch.tensor([-1., 1, 1] if side == 0 else [1., 1, 1], device=betas.device)
    v, j = result.vertices * mirror, result.joints * mirror
    return (v @ placement_R.transpose(-1, -2) + placement_t[:, None],
            j @ placement_R.transpose(-1, -2) + placement_t[:, None])

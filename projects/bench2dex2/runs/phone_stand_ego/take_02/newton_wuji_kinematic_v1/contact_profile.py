"""Author and verify stiffer contacts on selected stand colliders."""

from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdPhysics, Vt

from isaaclab_newton.physics import NewtonManager


CONTACT_SOLREF = (0.009, 1.0)
CONTACT_SOLIMP = (0.95, 0.995, 0.0005, 0.5, 2.0)
CONTACT_PROFILES = {"stiff": (1, 1.0, CONTACT_SOLREF), "preserve-friction": (0, 100.0, CONTACT_SOLREF),
                    "moderate": (1, 1.0, (0.013, 1.0))}


def configure_stand_contact(source, output, parts=("tray",), profile="stiff"):
    """Copy the stand asset and tune the selected colliders without editing geometry."""
    source = Path(source)
    output = Path(output)
    priority, mix, reference = CONTACT_PROFILES[profile]
    if source.resolve() == output.resolve():
        raise ValueError("The tuned stand asset must have a separate output path.")
    stage = Usd.Stage.Open(Usd.Stage.Open(str(source)).Flatten())
    root = stage.GetDefaultPrim()
    for part in parts:
        body = root.GetChild(part)
        if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"Stand part is missing or lacks a rigid body: {part}")
        colliders = [prim for prim in Usd.PrimRange(body)
                     if prim.HasAPI(UsdPhysics.CollisionAPI)]
        if not colliders:
            raise ValueError(f"Stand part has no colliders: {part}")
        for prim in colliders:
            prim.CreateAttribute("mjc:priority", Sdf.ValueTypeNames.Int).Set(priority)
            prim.CreateAttribute("mjc:solmix", Sdf.ValueTypeNames.Double).Set(mix)
            prim.CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set(Vt.DoubleArray(reference))
            prim.CreateAttribute("mjc:solimp", Sdf.ValueTypeNames.DoubleArray).Set(Vt.DoubleArray(CONTACT_SOLIMP))
    if not stage.GetRootLayer().Export(str(output)):
        raise ValueError(f"Failed to export the tuned stand asset to {output}")
    return output


def check_stand_contact(parts=("tray",), profile="stiff"):
    """Verify the stand attributes arrived in the native MJWarp geometry arrays."""
    solver = NewtonManager._solver
    model = NewtonManager.get_model()
    shape_map = solver.mjc_geom_to_newton_shape.numpy()
    shapes = np.asarray(model.shape_label)
    expected_priority, expected_mix, expected_reference = CONTACT_PROFILES[profile]
    solref = np.broadcast_to(solver.mjw_model.geom_solref.numpy(), (*shape_map.shape, 2))
    solimp = np.broadcast_to(solver.mjw_model.geom_solimp.numpy(), (*shape_map.shape, 5))
    priority = np.broadcast_to(solver.mjw_model.geom_priority.numpy(), shape_map.shape)
    mix = np.broadcast_to(solver.mjw_model.geom_solmix.numpy(), shape_map.shape)
    labels = shapes[shape_map.clip(min=0)]
    for part in parts:
        mask = (shape_map >= 0) & (np.char.find(labels, f"/stand/{part}/") >= 0)
        if not mask.any(axis=1).all():
            raise ValueError(f"MJWarp geometry mapping lacks stand colliders for {part}")
        if (not np.all(priority[mask] == expected_priority)
                or not np.allclose(mix[mask], expected_mix)
                or not np.allclose(solref[mask], expected_reference)
                or not np.allclose(solimp[mask], CONTACT_SOLIMP)):
            raise ValueError(f"MJWarp did not import the stand contact profile for {part}. "
                             f"Priority: {np.unique(priority[mask]).tolist()}, "
                             f"solmix: {np.unique(mix[mask]).tolist()}, "
                             f"solref: {np.unique(solref[mask], axis=0).tolist()}, "
                             f"solimp: {np.unique(solimp[mask], axis=0).tolist()}.")

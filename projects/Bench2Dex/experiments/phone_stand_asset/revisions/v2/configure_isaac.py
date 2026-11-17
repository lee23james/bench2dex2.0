"""Apply the same estimated passive friction torques used in the MJCF asset."""
import torch


def configure_passive_friction(stand, design):
    """Call after sim.reset(), before executing or evaluating the stand.

    Isaac Sim 5.x exposes static/dynamic/viscous effort properties at runtime.
    USD legacy jointFriction uses a different, load-dependent coefficient.
    """
    values = []
    for name in stand.joint_names:
        key = "lower_friction_nm" if name == "lower_hinge" else "upper_friction_nm"
        values.append(design["joint_physics"][key])
    static = torch.tensor([values], dtype=torch.float32, device=stand.device)
    stand.write_joint_friction_coefficient_to_sim(static)
    stand.write_joint_dynamic_friction_coefficient_to_sim(static)
    stand.write_joint_viscous_friction_coefficient_to_sim(
        torch.full_like(static, design["joint_physics"]["damping_nm_s"]))

"""Build editable three-body phone-stand assets from an Astra design specification."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parent
COLORS = {"white": [0.86, 0.87, 0.86, 1], "pad": [0.62, 0.64, 0.63, 1],
          "metal": [0.72, 0.74, 0.74, 1], "rubber": [0.23, 0.24, 0.23, 1]}


def rounded_plate(length, width, thickness, radius):
    """Closed, convex rounded rectangular prism with a Z extrusion."""
    radius = min(radius, length / 2, width / 2)
    ring = []
    for cx, cy, start in [(length / 2 - radius, width / 2 - radius, 0),
                          (-length / 2 + radius, width / 2 - radius, 90),
                          (-length / 2 + radius, -width / 2 + radius, 180),
                          (length / 2 - radius, -width / 2 + radius, 270)]:
        for angle in np.linspace(start, start + 90, 9):
            a = math.radians(angle)
            ring.append([cx + radius * math.cos(a), cy + radius * math.sin(a)])
    ring = np.array(ring)
    count = len(ring)
    vertices = np.vstack([np.column_stack([ring, np.full(count, -thickness / 2)]),
                          np.column_stack([ring, np.full(count, thickness / 2)]),
                          [[0, 0, -thickness / 2], [0, 0, thickness / 2]]])
    faces = []
    for i in range(count):
        j = (i + 1) % count
        faces.extend([[2 * count, j, i], [2 * count + 1, i + count, j + count],
                      [i, j, j + count], [i, j + count, i + count]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    assert mesh.is_watertight and mesh.volume > 0
    return mesh


def rotation_y(angle):
    return trimesh.transformations.rotation_matrix(angle, [0, 1, 0])


def transform_at(position, angle=0):
    transform = rotation_y(angle)
    transform[:3, 3] = position
    return transform


def geometry(design):
    dims = design["measured_m"]
    p = design["parameters"]
    base_l, base_w, base_t = dims["base"]
    tray_l, tray_w, tray_t = dims["tray"]
    arm_l = dims["axis_distance"]
    pieces = {"base": [], "arm": [], "tray": []}

    def add(part, name, mesh, center, material="white", collision=True):
        mesh.apply_translation(center)
        pieces[part].append({"name": name, "mesh": mesh, "material": material,
                             "collision": collision})

    def box(part, name, size, center, material="white", collision=True):
        add(part, name, trimesh.creation.box(size), center, material, collision)

    def cylinder(part, name, radius, width, center):
        mesh = trimesh.creation.cylinder(radius=radius, height=width, sections=32)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
        add(part, name, mesh, center)

    add("base", "rounded_base", rounded_plate(base_l, base_w, base_t,
        p["base_corner_radius"]), [base_l / 2, 0, base_t / 2])
    for x in [0.018, base_l - 0.018]:
        for y in [-base_w / 2 + .009, base_w / 2 - .009]:
            box("base", f"foot_{x}_{y}", [.018, .012, .001],
                [x, y, .0005], "rubber", False)
    pivot = [p["pivot_x"], 0, dims["lower_pivot_height"]]
    for side in [-1, 1]:
        y = side * (p["lower_hinge_width"] / 2 - .004)
        box("base", f"hinge_support_{side}", [.017, .008, .014],
            [pivot[0], y, .013])
    cylinder("base", "lower_hinge_caps", p["hinge_radius"],
             p["lower_hinge_width"], pivot)
    sleeve_l = arm_l * p["sleeve_fraction"]
    box("arm", "lower_sleeve", [sleeve_l, p["arm_width"], p["arm_thickness"]],
        [sleeve_l / 2, 0, 0])
    box("arm", "inner_fixed_extension",
        [arm_l - sleeve_l + .008, p["inner_width"], p["inner_thickness"]],
        [(sleeve_l + arm_l) / 2 - .004, 0, 0], "metal")
    cylinder("arm", "upper_hinge_barrel", p["hinge_radius"],
             p["upper_hinge_width"], [arm_l, 0, 0])

    top = -p["tray_hinge_from_top"]
    bottom = tray_l + top
    neck_l = p["tray_neck_length"]
    shoulder = bottom - neck_l
    offset = p["tray_hinge_offset"]
    main_l = shoulder - top
    add("tray", "wide_panel", rounded_plate(main_l, tray_w, tray_t,
        p["tray_corner_radius"]), [(top + shoulder) / 2, 0, offset])
    add("tray", "narrow_neck", rounded_plate(neck_l + .002,
        p["tray_neck_width"], tray_t, .003),
        [(shoulder + bottom) / 2 - .001, 0, offset])
    add("tray", "front_pad", rounded_plate(main_l - .004, tray_w - .004, .0006,
        max(.001, p["tray_corner_radius"] - .001)),
        [(top + shoulder) / 2, 0, offset + tray_t / 2 + .0003], "pad", False)
    box("tray", "neck_pad", [neck_l - .002, p["tray_neck_width"] - .004, .0006],
        [(shoulder + bottom) / 2, 0, offset + tray_t / 2 + .0003], "pad", False)
    box("tray", "hinge_mount", [.016, min(.025, tray_w), offset],
        [0, 0, offset / 2])
    for side in [-1, 1]:
        y = side * (p["tray_neck_width"] / 2 + p["hook_width"] / 2)
        box("tray", f"hook_bridge_{side}", [.009, p["hook_width"] + .006, .008],
            [bottom - .006, y, offset])
        box("tray", f"hook_support_{side}", [.009, p["hook_width"], p["hook_projection"]],
            [bottom - .006, y, offset + p["hook_projection"] / 2])
        box("tray", f"hook_lip_{side}", [p["hook_lip"], p["hook_width"], .005],
            [bottom - .006 - p["hook_lip"] / 2, y, offset + p["hook_projection"]])
    return pieces, np.array(pivot)


def part_inertia(pieces, mass):
    """Distribute the estimated part mass over its component solids."""
    mesh = trimesh.util.concatenate([s["mesh"] for s in pieces if s["collision"]])
    props = mesh.mass_properties
    density_scale = mass / props["mass"]
    return props["center_mass"], props["inertia"] * density_scale


def pose_transforms(design, pivot, alpha, upper):
    lower = -math.radians(alpha)
    root = np.eye(4)
    arm = transform_at(pivot, lower)
    local = transform_at([design["measured_m"]["axis_distance"], 0, 0],
                         math.radians(upper))
    return {"base": root, "arm": arm, "tray": arm @ local}


def write_usd(out, pieces, design, pivot, pose_name, root_fixed=False):
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, "/PhoneStand")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomDataByKey("design_provenance", "Astra API geometry specification with local deterministic export")
    root.GetPrim().SetCustomDataByKey("extension_fixed_m", design["measured_m"]["axis_distance"])
    physics_material = UsdShade.Material.Define(stage, "/PhoneStand/Materials/contact")
    contact = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
    contact.CreateStaticFrictionAttr(.8)
    contact.CreateDynamicFrictionAttr(.65)
    contact.CreateRestitutionAttr(0)
    materials = {}
    for name, color in COLORS.items():
        material = UsdShade.Material.Define(stage, "/PhoneStand/Materials/" + name)
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Shader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color[:3]))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.55)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[name] = material
    transforms = pose_transforms(design, pivot, *design["poses_deg"][pose_name])
    for part, solids in pieces.items():
        body = UsdGeom.Xform.Define(stage, "/PhoneStand/" + part)
        matrix = transforms[part]
        body.AddTranslateOp().Set(Gf.Vec3d(*matrix[:3, 3]))
        quaternion = trimesh.transformations.quaternion_from_matrix(matrix)
        body.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
            Gf.Quatd(float(quaternion[0]), Gf.Vec3d(*quaternion[1:])))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        if part == "base":
            UsdPhysics.ArticulationRootAPI.Apply(body.GetPrim())
        mass = design["mass_kg"][part]
        com, inertia = part_inertia(solids, mass)
        eigenvalues, eigenvectors = np.linalg.eigh(inertia)
        if np.linalg.det(eigenvectors) < 0:
            eigenvectors[:, 0] *= -1
        eig_transform = np.eye(4)
        eig_transform[:3, :3] = eigenvectors
        axes = trimesh.transformations.quaternion_from_matrix(eig_transform)
        mi = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mi.CreateMassAttr(mass)
        mi.CreateCenterOfMassAttr(Gf.Vec3f(*com))
        mi.CreateDiagonalInertiaAttr(Gf.Vec3f(*eigenvalues))
        mi.CreatePrincipalAxesAttr(Gf.Quatf(float(axes[0]), Gf.Vec3f(*axes[1:])))
        for index, item in enumerate(solids):
            mesh = item["mesh"]
            prim = UsdGeom.Mesh.Define(stage, f"/PhoneStand/{part}/shape_{index}")
            prim.GetPrim().SetDisplayName(item["name"])
            prim.CreatePointsAttr(mesh.vertices.tolist())
            prim.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
            prim.CreateFaceVertexIndicesAttr(mesh.faces.flatten().tolist())
            prim.CreateSubdivisionSchemeAttr("none")
            UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(materials[item["material"]])
            if item["collision"]:
                UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(prim.GetPrim()).CreateApproximationAttr("convexHull")
                UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(
                    physics_material, materialPurpose="physics")
    for name, parent, child, anchor, limits in [
        ("lower_hinge", "base", "arm", pivot, (-100, 0)),
        ("upper_hinge", "arm", "tray", [design["measured_m"]["axis_distance"], 0, 0], (0, 170)),
    ]:
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/PhoneStand/" + name)
        joint.CreateBody0Rel().SetTargets(["/PhoneStand/" + parent])
        joint.CreateBody1Rel().SetTargets(["/PhoneStand/" + child])
        joint.CreateAxisAttr("Y")
        joint.CreateLocalPos0Attr(Gf.Vec3f(*anchor))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateLocalRot0Attr(Gf.Quatf(1))
        joint.CreateLocalRot1Attr(Gf.Quatf(1))
        joint.CreateLowerLimitAttr(limits[0])
        joint.CreateUpperLimitAttr(limits[1])
        # PhysX friction is a coefficient. MuJoCo torque friction is stored separately.
        joint.GetPrim().AddAppliedSchema("PhysxJointAPI")
        joint.GetPrim().CreateAttribute("physxJoint:jointFriction",
                                       Sdf.ValueTypeNames.Float).Set(.5)
    if root_fixed:
        joint = UsdPhysics.FixedJoint.Define(stage, "/PhoneStand/fixed_base")
        joint.CreateBody1Rel().SetTargets(["/PhoneStand/base"])
    stage.GetRootLayer().Save()


def write_mjcf(out, pieces, design, pivot, mesh_names):
    root = ET.Element("mujoco", model="phone_stand")
    ET.SubElement(root, "compiler", angle="radian", meshdir="meshes", inertiafromgeom="false")
    ET.SubElement(root, "option", timestep=".002", gravity="0 0 -9.81", integrator="implicitfast")
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", friction=".8 .005 .0001", condim="3", solref=".004 1",
                  solimp=".95 .99 .001")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", ambient=".3 .3 .3", diffuse=".35 .35 .35", specular=".1 .1 .1")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="flat", rgb1=".95 .95 .95", width="64", height="64")
    for name in mesh_names:
        ET.SubElement(asset, "mesh", name=name, file=name + ".stl")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 -.3 .7", dir="0 0 -1", diffuse=".5 .5 .5")
    ET.SubElement(world, "geom", name="floor", type="plane", size="1 1 .01", rgba=".85 .82 .76 1")
    parent = world
    for part in ["base", "arm", "tray"]:
        position = {"base": [0, 0, .0005], "arm": pivot,
                    "tray": [design["measured_m"]["axis_distance"], 0, 0]}[part]
        body = ET.SubElement(parent, "body", name=part,
                             pos=" ".join(map(str, position)))
        if part == "base":
            ET.SubElement(body, "freejoint", name="root")
        else:
            lower = part == "arm"
            name = "lower_hinge" if lower else "upper_hinge"
            friction = design["joint_physics"]["lower_friction_nm" if lower else "upper_friction_nm"]
            ET.SubElement(body, "joint", name=name, type="hinge", axis="0 1 0",
                          range="-1.745329 0" if lower else "0 2.96706",
                          frictionloss=str(friction),
                          damping=str(design["joint_physics"]["damping_nm_s"]),
                          solreffriction=".002 1", solimpfriction=".9999 .9999 .001")
        mass = design["mass_kg"][part]
        com, inertia = part_inertia(pieces[part], mass)
        packed = [inertia[0, 0], inertia[1, 1], inertia[2, 2],
                  inertia[0, 1], inertia[0, 2], inertia[1, 2]]
        ET.SubElement(body, "inertial", pos=" ".join(map(str, com)), mass=str(mass),
                      fullinertia=" ".join(map(str, packed)))
        for i, solid in enumerate(pieces[part]):
            ET.SubElement(body, "geom", name=f"{part}_{i}", type="mesh", mesh=f"{part}_{i}",
                          rgba=" ".join(map(str, COLORS[solid["material"]])),
                          contype="1" if solid["collision"] else "0",
                          conaffinity="1" if solid["collision"] else "0")
        parent = body
    keyframe = ET.SubElement(root, "keyframe")
    for name, (alpha, upper) in design["poses_deg"].items():
        qpos = [0, 0, .0005, 1, 0, 0, 0, -math.radians(alpha), math.radians(upper)]
        ET.SubElement(keyframe, "key", name=name, qpos=" ".join(map(str, qpos)))
    ET.indent(root)
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)


def build():
    parser = argparse.ArgumentParser()
    parser.add_argument("--design", type=Path, default=ROOT / "design.json")
    args = parser.parse_args()
    design = json.loads(args.design.read_text())
    measured = design["measured_m"]
    for key in ("base", "tray"):
        if len(measured[key]) != 3 or min(measured[key]) <= 0:
            raise ValueError(f"{key} must contain three positive dimensions in meters")
    if measured["axis_distance"] <= 0 or measured["lower_pivot_height"] <= 0:
        raise ValueError("Hinge measurements must be positive, in meters")
    out = ROOT / "generated"
    meshes = out / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    pieces, pivot = geometry(design)
    mesh_names = []
    for part, solids in pieces.items():
        for i, solid in enumerate(solids):
            name = f"{part}_{i}"
            solid["mesh"].export(meshes / (name + ".stl"))
            mesh_names.append(name)
    for pose in design["poses_deg"]:
        write_usd(out / f"phone_stand_{pose}.usda", pieces, design, pivot, pose)
        scene = trimesh.Scene()
        transforms = pose_transforms(design, pivot, *design["poses_deg"][pose])
        for part, solids in pieces.items():
            for i, solid in enumerate(solids):
                mesh = solid["mesh"].copy()
                mesh.visual.vertex_colors = (np.array(COLORS[solid["material"]]) * 255).astype(np.uint8)
                scene.add_geometry(mesh, node_name=f"{part}_{i}", transform=transforms[part])
        scene.export(out / f"phone_stand_{pose}.glb")
    write_usd(out / "phone_stand_open_fixed_base.usda", pieces, design, pivot, "open", True)
    write_mjcf(out / "phone_stand.xml", pieces, design, pivot, mesh_names)
    print(f"Generated {len(pieces)} rigid bodies, 2 passive hinges in {out}")


if __name__ == "__main__":
    build()

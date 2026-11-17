"""Build the measured three-body stand, passive joints and free-base tabletop scene."""
from __future__ import annotations

import argparse
import json
import math
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from shape_geometry import geometry

ROOT = Path(__file__).resolve().parent
COLORS = {
    "white": [.9,.91,.9,1], "inner": [.84,.85,.84,1],
    "pad": [.65,.67,.65,1], "pad_ridge": [.77,.78,.76,1],
    "metal": [.55,.57,.57,1], "rubber": [.25,.26,.25,1],
    "slot": [.17,.18,.18,1],
}


def rotation_y(angle):
    return trimesh.transformations.rotation_matrix(angle, [0, 1, 0])


def transform_at(position, angle=0):
    transform = rotation_y(angle)
    transform[:3, 3] = position
    return transform


def part_inertia(pieces, mass):
    """Distribute the estimated part mass over its component solids."""
    mesh = trimesh.util.concatenate([s["mesh"] for s in pieces if s["collision"]])
    props = mesh.mass_properties
    density_scale = mass / props["mass"]
    return props["center_mass"], props["inertia"] * density_scale


def pose_transforms(design, pivot, lower_opening, upper_opening):
    lower = -math.radians(design["kinematics"]["lower_fold_elevation_deg"] + lower_opening)
    root = np.eye(4)
    arm = transform_at(pivot, lower)
    local = transform_at([design["dimensions_m"]["axis_distance"], 0, 0],
                         math.radians(180 - upper_opening))
    return {"base": root, "arm": arm, "tray": arm @ local}


def write_usd(out, pieces, design, pivot, pose_name, root_fixed=False):
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, "/PhoneStand")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomDataByKey("design_provenance", "Astra v2 photo shape; v4 thin-plate estimate and horizontal zero-degree folded rest")
    root.GetPrim().SetCustomDataByKey("extension_fixed_m", design["dimensions_m"]["axis_distance"])
    physics_material = UsdShade.Material.Define(stage, "/PhoneStand/Materials/contact")
    contact = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
    contact.CreateStaticFrictionAttr(design["contact_physics"]["static_friction"])
    contact.CreateDynamicFrictionAttr(design["contact_physics"]["dynamic_friction"])
    contact.CreateRestitutionAttr(design["contact_physics"]["restitution"])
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
            body.GetPrim().AddAppliedSchema("PhysxArticulationAPI")
            body.GetPrim().CreateAttribute("physxArticulation:enabledSelfCollisions",Sdf.ValueTypeNames.Bool).Set(True)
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
            if not item["visual"]:
                prim.CreateVisibilityAttr("invisible")
            UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(materials[item["material"]])
            if item["collision"]:
                UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
                prim.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
                prim.GetPrim().CreateAttribute("physxCollision:contactOffset",Sdf.ValueTypeNames.Float).Set(.0002)
                prim.GetPrim().CreateAttribute("physxCollision:restOffset",Sdf.ValueTypeNames.Float).Set(0)
                UsdPhysics.MeshCollisionAPI.Apply(prim.GetPrim()).CreateApproximationAttr("convexHull")
                UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(
                    physics_material, materialPurpose="physics")
    for name, parent, child, anchor, limits in [
        ("lower_hinge", "base", "arm", pivot, (0, design["kinematics"]["lower_opening_limit_deg"])),
        ("upper_hinge", "arm", "tray", [design["dimensions_m"]["axis_distance"], 0, 0], (0, design["kinematics"]["upper_opening_limit_deg"])),
    ]:
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/PhoneStand/" + name)
        joint.CreateBody0Rel().SetTargets(["/PhoneStand/" + parent])
        joint.CreateBody1Rel().SetTargets(["/PhoneStand/" + child])
        joint.CreateAxisAttr("Y")
        joint.CreateLocalPos0Attr(Gf.Vec3f(*anchor))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        # Both positive coordinates open about parent -Y. Frames encode the
        # photo-aligned folded rest, so joint coordinates start at zero.
        frame_flip = trimesh.transformations.rotation_matrix(math.pi,[1,0,0])
        rest = rotation_y(-math.radians(design["kinematics"]["lower_fold_elevation_deg"])) if name=="lower_hinge" else rotation_y(math.pi)
        def quat(matrix):
            v=trimesh.transformations.quaternion_from_matrix(matrix)
            return Gf.Quatf(float(v[0]),Gf.Vec3f(*v[1:]))
        joint.CreateLocalRot0Attr(quat(rest @ frame_flip))
        joint.CreateLocalRot1Attr(quat(frame_flip))
        joint.CreateLowerLimitAttr(limits[0])
        joint.CreateUpperLimitAttr(limits[1])
        # Native Isaac Sim 5.1 per-axis effort friction. USD angular viscous
        # coefficient is Nm/(degree/s); design uses Nm/(radian/s).
        joint.GetPrim().AddAppliedSchema("PhysxJointAxisAPI:angular")
        effort=design["joint_physics"]["lower_friction_nm" if name=="lower_hinge" else "upper_friction_nm"]
        for attr,value in [("staticFrictionEffort",effort),("dynamicFrictionEffort",effort),
                           ("viscousFrictionCoefficient",design["joint_physics"]["damping_nm_s"]*math.pi/180)]:
            joint.GetPrim().CreateAttribute("physxJointAxis:angular:"+attr,Sdf.ValueTypeNames.Float).Set(value)
    if root_fixed:
        joint = UsdPhysics.FixedJoint.Define(stage, "/PhoneStand/fixed_base")
        joint.CreateBody1Rel().SetTargets(["/PhoneStand/base"])
    stage.GetRootLayer().Save()


def write_mjcf(out, pieces, design, pivot, mesh_names):
    root = ET.Element("mujoco", model="phone_stand")
    ET.SubElement(root, "compiler", angle="radian", meshdir="meshes", inertiafromgeom="false")
    option=ET.SubElement(root, "option", timestep=".002", gravity="0 0 -9.81", integrator="implicitfast")
    ET.SubElement(option,"flag",filterparent="disable")
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", friction=".8 .005 .0001", condim="3", solref=".004 1",
                  solimp=".95 .99 .001")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", ambient=".55 .55 .55", diffuse=".6 .6 .6", specular=".1 .1 .1")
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
                    "tray": [design["dimensions_m"]["axis_distance"], 0, 0]}[part]
        rest_angle = -design["kinematics"]["lower_fold_elevation_deg"] if part=="arm" else (180 if part=="tray" else 0)
        q=trimesh.transformations.quaternion_from_matrix(rotation_y(math.radians(rest_angle)))
        body = ET.SubElement(parent, "body", name=part,quat=" ".join(map(str,q)),
                             pos=" ".join(map(str, position)))
        if part == "base":
            ET.SubElement(body, "freejoint", name="root")
        else:
            lower = part == "arm"
            name = "lower_hinge" if lower else "upper_hinge"
            friction = design["joint_physics"]["lower_friction_nm" if lower else "upper_friction_nm"]
            ET.SubElement(body, "joint", name=name, type="hinge", axis="0 -1 0",
                          range="0 "+str(math.radians(design["kinematics"]["lower_opening_limit_deg" if lower else "upper_opening_limit_deg"])),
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
                          group="0" if solid["visual"] else "3",
                          contype="1" if solid["collision"] else "0",
                          conaffinity="1" if solid["collision"] else "0")
        parent = body
    keyframe = ET.SubElement(root, "keyframe")
    for name, angles in design["poses_deg"].items():
        qpos = [0, 0, .0005, 1, 0, 0, 0, *np.radians(angles)]
        ET.SubElement(keyframe, "key", name=name, qpos=" ".join(map(str, qpos)))
    ET.indent(root)
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)


def write_scene(out,design):
    stage=Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage,1)
    world=UsdGeom.Xform.Define(stage,"/World")
    stage.SetDefaultPrim(world.GetPrim())
    scene=UsdPhysics.Scene.Define(stage,"/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
    scene.CreateGravityMagnitudeAttr(9.81)
    stand=UsdGeom.Xform.Define(stage,"/World/PhoneStand")
    stand.GetPrim().GetReferences().AddReference("phone_stand.usda")
    stand.AddTranslateOp().Set(Gf.Vec3d(0,0,.0005))
    table=UsdGeom.Cube.Define(stage,"/World/Table")
    table.CreateSizeAttr(1)
    table.AddTranslateOp().Set(Gf.Vec3d(.05,0,-.02))
    table.AddScaleOp().Set(Gf.Vec3f(.6,.5,.04))
    table.CreateDisplayColorAttr([Gf.Vec3f(.58,.48,.36)])
    UsdPhysics.CollisionAPI.Apply(table.GetPrim())
    material=UsdShade.Material.Define(stage,"/World/TableMaterial")
    surface=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    surface.CreateStaticFrictionAttr(design["contact_physics"]["static_friction"])
    surface.CreateDynamicFrictionAttr(design["contact_physics"]["dynamic_friction"])
    surface.CreateRestitutionAttr(0)
    UsdShade.MaterialBindingAPI.Apply(table.GetPrim()).Bind(material,materialPurpose="physics")
    from pxr import UsdLux
    light=UsdLux.DomeLight.Define(stage,"/World/Light")
    light.CreateIntensityAttr(650)
    camera=UsdGeom.Camera.Define(stage,"/World/Camera")
    eye=Gf.Vec3d(.31,-.36,.26)
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye,Gf.Vec3d(.065,0,.07),Gf.Vec3d(0,0,1)).GetInverse())
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01,10))
    stage.GetRootLayer().Save()


def build():
    started=time.perf_counter()
    started_at=datetime.now(timezone.utc).isoformat()
    parser = argparse.ArgumentParser()
    parser.add_argument("--design", type=Path, default=ROOT / "design.json")
    args = parser.parse_args()
    design = json.loads(args.design.read_text())
    measured = design["dimensions_m"]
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
                if not solid["visual"]:
                    continue
                mesh = solid["mesh"].copy()
                mesh.visual.vertex_colors = (np.array(COLORS[solid["material"]]) * 255).astype(np.uint8)
                scene.add_geometry(mesh, node_name=f"{part}_{i}", transform=transforms[part])
        scene.export(out / f"phone_stand_{pose}.glb")
    # Main entry is free-base and fully folded. Fixed-base variants are not
    # exported as task assets; validators use isolated diagnostic constraints.
    write_usd(out / "phone_stand.usda", pieces, design, pivot, "folded")
    write_scene(out / "phone_stand_tabletop.usda",design)
    write_mjcf(out / "phone_stand.xml", pieces, design, pivot, mesh_names)
    record={"asset_id":design["asset_id"],"revision":design["revision"],
        "started_at_utc":started_at,"finished_at_utc":datetime.now(timezone.utc).isoformat(),
        "build_elapsed_seconds":time.perf_counter()-started,
        "design_sha256":hashlib.sha256(args.design.read_bytes()).hexdigest(),
        "script_sha256":{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                         for name in ["build_asset.py","shape_geometry.py"]},
        "rigid_bodies":len(pieces),"passive_joints":2,"default_pose":"folded", "base":"free"}
    (out/"build_record.json").write_text(json.dumps(record,indent=2))
    print(f"Generated {len(pieces)} rigid bodies, 2 passive hinges in {out}")


if __name__ == "__main__":
    build()

"""Open the folded stand in an interactive Isaac Sim viewport, paused."""
from pathlib import Path
from isaacsim import SimulationApp

root = Path(__file__).resolve().parent
scene = root / "generated" / "phone_stand_tabletop.usda"
app = SimulationApp({"headless": False, "multi_gpu": False, "open_usd": str(scene),
                     "create_new_stage": False, "window_width": 1440, "window_height": 900})
try:
    import omni.timeline
    import omni.ui as ui
    import omni.usd
    from pxr import Sdf, Gf, Usd, UsdGeom
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file

    ctx = omni.usd.get_context()
    if not ctx.get_stage() or not ctx.get_stage().GetPrimAtPath("/World/PhoneStand/base"):
        raise RuntimeError(f"Could not open {scene}")
    while ctx.get_stage_loading_status()[2]:
        app.update()
    for _ in range(20):
        app.update()
    viewport = get_active_viewport()
    stage = ctx.get_stage()
    def show_pose(name):
        omni.timeline.get_timeline_interface().stop()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            stand = stage.GetPrimAtPath("/World/PhoneStand")
            recording = stage.GetPrimAtPath("/World/RecordedReach")
            if name == "robot":
                stand.SetActive(False)
                if not recording:
                    recording = UsdGeom.Xform.Define(stage,"/World/RecordedReach").GetPrim()
                recording.SetActive(True)
                recording.GetReferences().SetReferences(
                    [Sdf.Reference(str(root/"pretest/robot_reach_snapshot.usda"))])
                eye, target = (.21,.46,.32), (.050,0,.046)
            else:
                if recording:
                    recording.SetActive(False)
                stand.SetActive(True)
                asset = root / "generated" / f"phone_stand_{name}.usda"
                stand.GetReferences().SetReferences([Sdf.Reference(str(asset))])
                height = .022 if name == "folded" else .067
                eye, target = (.17,-.34,height+.105), (.066,0,height)
            cam = UsdGeom.Camera.Define(stage, "/World/InspectionCamera")
            transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),
                                                Gf.Vec3d(0,0,1)).GetInverse()
            cam.MakeMatrixXform().Set(transform)
            cam.CreateFocalLengthAttr(34)
            cam.CreateClippingRangeAttr((.005,5))
            viewport.camera_path = cam.GetPath()
    panel = ui.Window("Phone stand | Inspection",width=230,height=180)
    with panel.frame:
        with ui.VStack(spacing=3):
            for label,pose in [("1  Fully folded","folded"),("2  Arm raised","raised"),
                               ("3  Tray open","tray_open"),("4  Hooks open","open"),
                               ("5  Robot reach (snapshot)","robot")]:
                ui.Button(label,clicked_fn=lambda pose=pose:show_pose(pose))
    for pose, snapshot in [("robot", root/"pretest/robot_reach.png"),
                           ("folded", root/"generated/isaac_viewport_folded.png")]:
        show_pose(pose)
        for _ in range(45):
            app.update()
        capture = capture_viewport_to_file(viewport, file_path=str(snapshot))
        for _ in range(10):
            app.update()
    print("STAND_VIEWPORT_READY", ctx.get_stage().GetRootLayer().identifier, flush=True)
    while app.is_running():
        app.update()
finally:
    app.close()

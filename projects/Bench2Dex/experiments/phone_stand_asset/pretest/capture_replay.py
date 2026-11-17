"""Render measured robot joint replay in Isaac 6; no new physical execution."""
from pathlib import Path
from isaacsim import SimulationApp
out=Path(__file__).resolve().parent
app=SimulationApp({"headless":True,"multi_gpu":False,"open_usd":str(out/"robot_replay.usda"),"create_new_stage":False})
import omni.usd
from pxr import Gf,Usd,UsdGeom,UsdLux
from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
s=omni.usd.get_context().get_stage()
# The object is only a final-pose visual reference in this robot joint replay.
with Usd.EditContext(s,s.GetSessionLayer()):
 cam=UsdGeom.Camera.Define(s,"/Camera")
 cam.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.2,1.05,.95),Gf.Vec3d(0,-.1,.12),Gf.Vec3d(0,0,1)).GetInverse())
 cam.CreateFocalLengthAttr(30)
 UsdLux.DomeLight.Define(s,"/Light").CreateIntensityAttr(650)
vp=get_active_viewport();vp.camera_path="/Camera";vp.set_texture_resolution((800,450))
frames=out/"replay_frames";frames.mkdir(exist_ok=True)
ctx=omni.usd.get_context()
for i,t in enumerate(range(0,960,12)):
 ctx.get_stage().SetInterpolationType(Usd.InterpolationTypeLinear)
 # Time changes USD transforms without starting the physics timeline.
 import omni.timeline
 omni.timeline.get_timeline_interface().set_current_time(t/120)
 for _ in range(3):app.update()
 capture=capture_viewport_to_file(vp,file_path=str(frames/f"{i:04d}.png"))
 for _ in range(3):app.update()
print("REPLAY_SAVED",flush=True)
app.close(wait_for_replicator=False,skip_cleanup=True)

"""Render recorded Isaac rigid-body states using the matching MJCF visual meshes; no physics stepping."""
import json
import os
from pathlib import Path
os.environ.setdefault("MUJOCO_GL","egl")
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

out=Path(__file__).resolve().parent
record=json.loads((out/"isaac_traces.json").read_text())
model=mujoco.MjModel.from_xml_path(str(out.parent/"generated"/"phone_stand.xml"))
model.vis.global_.offwidth=800
model.vis.global_.offheight=450
cam=mujoco.MjvCamera()
cam.azimuth=98
cam.elevation=-10
cam.distance=.32
font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
with mujoco.Renderer(model,450,800) as renderer:
    for name,clip in record["clips"].items():
        data=mujoco.MjData(model)
        samples=clip["samples"]
        cam.lookat[:]=[.068,0,.026 if name=="reset" else .065]
        writer=imageio_ffmpeg.write_frames(str(out/(name+".mp4")),(800,450),fps=30,codec="libx264",macro_block_size=2,output_params=["-movflags","+faststart"])
        writer.send(None)
        for row in samples[::4]:
            data.qpos[:7]=row["root_xyz_wxyz"]
            if clip["fixed_base"]:
                data.qpos[1]-=samples[0]["root_xyz_wxyz"][1]
            data.qpos[7:]=np.radians(row["joint_deg"])
            mujoco.mj_forward(model,data)
            renderer.update_scene(data,cam)
            img=Image.fromarray(renderer.render())
            draw=ImageDraw.Draw(img)
            draw.rectangle((0,0,800,27),fill=(33,41,49))
            q=row["joint_deg"]
            draw.text((8,4),f'Isaac PhysX | {name} | {row["t"]:.2f} s   Lower {q[0]:.1f} deg   Upper {q[1]:.1f} deg   Torque Y {row["body_torque_world_y_Nm"]:.2f} Nm',font=font,fill="white")
            writer.send(np.asarray(img).tobytes())
        writer.close()
        if name=="release":
            left=Image.open(out/"real_end.jpg")
            pair=Image.new("RGB",(1600,450))
            pair.paste(left,(0,0));pair.paste(img,(800,0))
            draw=ImageDraw.Draw(pair)
            draw.rectangle((0,0,800,27),fill=(33,41,49))
            draw.text((8,4),"Real side view | 15.60 s | 1 s after reference frame",font=font,fill="white")
            pair.save(out/"release_comparison.jpg",quality=92)

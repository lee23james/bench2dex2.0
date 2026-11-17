import os,json,math
from pathlib import Path
os.environ.setdefault('MUJOCO_GL','egl')
import mujoco,numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path('/home/guagua/Bench2Dex/experiments/phone_stand_asset')
OUT=ROOT/'reviews/hook_direction_20261111'
references=[('current_folded_hook',ROOT/'generated/phone_stand.xml'),
 ('outward_open_hook',OUT/'open_hook_reference/reference.xml')]
for label,path in references:
 model=mujoco.MjModel.from_xml_path(str(path));data=mujoco.MjData(model)
 key=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_KEY,'open')
 mujoco.mj_resetDataKeyframe(model,data,key);mujoco.mj_forward(model,data)
 model.vis.global_.offwidth=900;model.vis.global_.offheight=700
 renderer=mujoco.Renderer(model,height=700,width=900)
 bid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'tray')
 center=data.xpos[bid]+data.xmat[bid].reshape(3,3)@np.array([.066,0,.01])
 camera=mujoco.MjvCamera();camera.lookat[:]=center;camera.distance=.15;camera.azimuth=110;camera.elevation=-10
 renderer.update_scene(data,camera)
 Image.fromarray(renderer.render()).save(OUT/(label+'.png'))
 renderer.close()
 if label=='outward_open_hook':
  result={}
  for pose in ['open','folded']:
   mujoco.mj_resetDataKeyframe(model,data,mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_KEY,pose));mujoco.mj_forward(model,data)
   result[pose]=[{'pair':[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(g)) for g in c.geom],'penetration_m':float(-c.dist)} for c in data.contact if c.dist<-.0001]
  (OUT/'outward_static_reference_contacts.json').write_text(json.dumps({'scope':'Static geometric overlap checks only, no dynamic or robot execution tests','contacts':result},indent=2))
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',24)
canvas=Image.new('RGB',(1800,760),'white');draw=ImageDraw.Draw(canvas)
for i,(name,title) in enumerate([('current_folded_hook','Current v4: hooks frozen folded (-90 deg)'),('outward_open_hook','Open-photo reference: hooks outward (0 deg)')]):
 canvas.paste(Image.open(OUT/(name+'.png')),(i*900,60));draw.text((i*900+15,18),title,font=font,fill='#182e43')
canvas.save(OUT/'hook_direction_comparison.png')

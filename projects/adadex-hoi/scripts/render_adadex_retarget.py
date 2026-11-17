"""True-frontal selected human reference vs. interaction-mesh retargeting."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,json
from pathlib import Path
import av,cv2,numpy as np,pyrender,trimesh
from PIL import Image,ImageDraw,ImageFont
from audit_selected_hoi import ROOT,SNAP,load,object_parts,sha
from bench2dex2.surface_reconstruction import look_at
OUT=ROOT/'runs/accepted_right_v1/adadex_retarget'

def main():
 manifest,hands,track,design,fk,parts=load();r=np.load(OUT/'retarget.npz');g=np.load(OUT/'robot_geometry.npz');report=json.loads((OUT/'report.json').read_text());ids=r['frame_indices'];np.testing.assert_array_equal(ids,hands['frame_indices'])
 renderer=pyrender.OffscreenRenderer(640,468);center=np.array([.07,0,.075]);extent=.54;pose=look_at(center+[.8,0,0],center,up=np.array([0.,0.,1.]))
 font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';title=ImageFont.truetype(font,25);note=ImageFont.truetype(font,18)
 def header(image,a,b):
  p=Image.new('RGB',(640,72),(249,249,249));draw=ImageDraw.Draw(p);draw.text((14,3),a,font=title,fill=(35,35,35));draw.text((14,42),b,font=note,fill=(75,75,75));return np.vstack([np.asarray(p)[:,:,::-1],image])
 def render(meshes):
  scene=pyrender.Scene(bg_color=[.965,.975,.98,1],ambient_light=[.6,.6,.6])
  for m in meshes:
   pm=pyrender.Mesh.from_trimesh(m,smooth=False)
   for prim in pm.primitives:prim.material.doubleSided=True;prim.material.metallicFactor=.1;prim.material.roughnessFactor=.7
   scene.add(pm)
  scene.add(pyrender.OrthographicCamera(xmag=extent/2,ymag=extent*468/640/2,znear=.001,zfar=5),pose=pose)
  scene.add(pyrender.DirectionalLight(color=np.ones(3),intensity=1.1),pose=pose)
  rgb,_=renderer.render(scene,flags=pyrender.RenderFlags.SKIP_CULL_FACES);image=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
  y=int(round(468/2+center[2]/(extent*468/640)*468));cv2.line(image,(0,y),(639,y),(180,185,190),1,cv2.LINE_AA)
  return image
 class Writer:
  def __init__(self,name,w,fps):
   self.path=OUT/name;self.c=av.open(str(self.path),'w',options={'movflags':'+faststart'});self.s=self.c.add_stream('libx264',rate=fps);self.s.width=w;self.s.height=540;self.s.pix_fmt='yuv420p';self.s.thread_count=2;self.s.options={'crf':'17','preset':'fast'}
  def add(self,x):
   for p in self.s.encode(av.VideoFrame.from_ndarray(x,format='bgr24')):self.c.mux(p)
  def close(self):
   for p in self.s.encode():self.c.mux(p)
   self.c.close()
 writers=[Writer('human_to_sharpa_front.mp4',1280,30),Writer('human_to_sharpa_front_slow.mp4',1280,10),Writer('sharpa_front_only.mp4',640,30)]
 local=[trimesh.Trimesh(g[f'vertices_{j}'],g[f'faces_{j}'],process=False) for j in range(len(g['geom_sides']))]
 for j,m in enumerate(local):m.visual.face_colors=[105,165,192,255] if g['geom_sides'][j]==0 else [100,127,176,255]
 for k,f in enumerate(ids):
  W=np.linalg.inv(track['camera_T_world'][f]);objects=[m for _,m in object_parts(track,int(f),parts,fk,design)]
  for m in objects:m.apply_transform(W)
  human=[]
  for h,side in enumerate(['left','right']):
   v=hands['vertices_camera_m'][k,h]@W[:3,:3].T+W[:3,3];m=trimesh.Trimesh(v,hands['faces_'+side],process=False);m.visual.face_colors=[83,194,237,255] if h==0 else [79,132,222,255];human.append(m)
  robots=[]
  for j,m in enumerate(local):
   posed=m.copy();posed.apply_transform(g['poses_world'][k,j]);robots.append(posed)
  left=header(render(objects+human),'刚冻结版 · 人手参考',f'固定水平正面 | 源帧 {f} | 参考时间 {(f-80)/30:.2f}s')
  overlap=report['records'][k]['robot_object_proxy_overlap_mm']
  right=header(render(objects+robots),'交互网格重定向 · Sharpa 双手',f'运动学预览 / 非RL执行 | 碰撞代理重叠 {overlap:.1f}mm')
  image=np.hstack([left,right]);writers[0].add(image);writers[1].add(image);writers[2].add(right)
  if int(f) in [80,100,136,148,200,240,300,324]:cv2.imwrite(str(OUT/f'preview_{int(f):06d}.jpg'),image)
  if k%40==0:print('RENDER SHARPA',int(f),flush=True)
 for w in writers:w.close()
 validation={}
 for w in writers:
  n=0;times=[]
  with av.open(str(w.path)) as c:
   fps=float(c.streams.video[0].average_rate)
   for f in c.decode(video=0):n+=1;times.append(float(f.time))
  assert n==245 and all(b>a for a,b in zip(times,times[1:]));validation[w.path.name]={'frames':n,'fps':fps,'duration_s':n/fps,'all_frames_decoded':True,'sha256':sha(w.path)}
 assert all(sha(SNAP/x['file'])==x['sha256'] for x in manifest['files'])
 (OUT/'video_validation.json').write_text(json.dumps(validation,indent=2));print(json.dumps(validation,indent=2))

if __name__=='__main__':main()

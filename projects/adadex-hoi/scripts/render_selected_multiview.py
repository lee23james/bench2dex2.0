"""Render the frozen human and existing retarget from four synchronized cameras."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json
from pathlib import Path
import av,cv2,numpy as np,pyrender,trimesh
from PIL import Image,ImageDraw,ImageFont
from audit_selected_hoi import ROOT,SNAP,load,transforms,sha
from bench2dex2.surface_reconstruction import look_at

BASE=ROOT/'runs/accepted_right_v1/adadex_retarget'
OUT=BASE/'multiview'
VIEWS=[('front','正面',0,0),('oblique_left','左斜前方',45,20),('oblique_right','右斜前方',-45,20),('side','侧面',90,0)]

def main():
 OUT.mkdir(exist_ok=True);manifest,h,track,design,fk,parts=load();g=np.load(BASE/'robot_geometry.npz');q=np.load(BASE/'retarget.npz');ids=q['frame_indices'];np.testing.assert_array_equal(ids,h['frame_indices'])
 sources={str(p):sha(p) for p in [BASE/'robot_geometry.npz',BASE/'retarget.npz',SNAP/'hands.npz',SNAP/'object_track.npz']}
 font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';titlefont=ImageFont.truetype(font,24);notefont=ImageFont.truetype(font,18)
 def caption(image,title,note):
  top=Image.new('RGB',(640,72),(249,249,249));d=ImageDraw.Draw(top);d.text((14,4),title,font=titlefont,fill=(35,35,35));d.text((14,43),note,font=notefont,fill=(80,80,80));return np.vstack([np.asarray(top)[:,:,::-1],image])
 def gpu(mesh):
  result=pyrender.Mesh.from_trimesh(mesh,smooth=False)
  for primitive in result.primitives:primitive.material.doubleSided=True;primitive.material.metallicFactor=.1;primitive.material.roughnessFactor=.7
  return result
 scenes=[pyrender.Scene(bg_color=[.965,.975,.98,1],ambient_light=[.6,.6,.6]) for _ in range(2)]
 objectnodes=[]
 for scene in scenes:
  nodes=[]
  for part in parts:
   mesh=part['mesh'].copy();mesh.visual.face_colors=[95,197,114,255];nodes.append(scene.add(gpu(mesh)))
  objectnodes.append(nodes)
 # Sparse tabletop grid gives camera orientation without hiding below-plane geometry.
 lines=[]
 for y in np.arange(-.30,.301,.05):
  lines.append(trimesh.creation.cylinder(radius=.00009,segment=[[-.2,y,-.001],[.35,y,-.001]],sections=4))
 for x in np.arange(-.2,.351,.05):
  lines.append(trimesh.creation.cylinder(radius=.00009,segment=[[x,-.30,-.001],[x,.30,-.001]],sections=4))
 grid=trimesh.util.concatenate(lines);grid.visual.face_colors=[205,211,216,255];gridgpu=gpu(grid)
 for scene in scenes:scene.add(gridgpu)
 robotnodes=[]
 for j,side in enumerate(g['geom_sides']):
  m=trimesh.Trimesh(g[f'vertices_{j}'],g[f'faces_{j}'],process=False);m.visual.face_colors=[105,165,192,255] if side==0 else [100,127,176,255];robotnodes.append(scenes[1].add(gpu(m)))
 extent=.54;center=np.array([.07,0,.075]);cameras=[];lights=[];poses=[]
 for _,_,yaw,elev in VIEWS:
  a,e=np.deg2rad([yaw,elev]);direction=np.array([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)]);poses.append(look_at(center+.8*direction,center,up=np.array([0.,0.,1.])))
 for scene in scenes:
  cameras.append(scene.add(pyrender.OrthographicCamera(xmag=extent/2,ymag=extent*468/640/2,znear=.001,zfar=5),pose=poses[0]));lights.append(scene.add(pyrender.DirectionalLight(color=np.ones(3),intensity=1.1),pose=poses[0]))
 renderer=pyrender.OffscreenRenderer(640,468)
 class Writer:
  def __init__(self,name,w,height,fps=30):
   self.path=OUT/name;self.width=w;self.height=height;self.fps=fps;self.c=av.open(str(self.path),'w',options={'movflags':'+faststart'});self.s=self.c.add_stream('libx264',rate=fps);self.s.width=w;self.s.height=height;self.s.pix_fmt='yuv420p';self.s.thread_count=2;self.s.options={'crf':'17','preset':'fast'}
  def add(self,x):
   for packet in self.s.encode(av.VideoFrame.from_ndarray(x,format='bgr24')):self.c.mux(packet)
  def close(self):
   for packet in self.s.encode():self.c.mux(packet)
   self.c.close()
 humanmovie=Writer('human_four_views.mp4',1280,1080);robotmovie=Writer('sharpa_four_views.mp4',1280,1080)
 compare=[Writer(key+'_human_to_sharpa.mp4',1280,540) for key,_,_,_ in VIEWS]
 slow=Writer('oblique_left_human_to_sharpa_slow.mp4',1280,540,10);writers=[humanmovie,robotmovie,*compare,slow]
 handnodes=[]
 for k,f in enumerate(ids):
  W=np.linalg.inv(track['camera_T_world'][f]);Ts=transforms(track,design,fk,int(f))
  for scene,nodes in zip(scenes,objectnodes):
   for part,node in zip(parts,nodes):scene.set_pose(node,W@Ts[part['body']])
  for node in handnodes:scenes[0].remove_node(node)
  handnodes=[]
  for side,name in enumerate(['left','right']):
   v=h['vertices_camera_m'][k,side]@W[:3,:3].T+W[:3,3];m=trimesh.Trimesh(v,h['faces_'+name],process=False);m.visual.face_colors=[83,194,237,255] if side==0 else [79,132,222,255];handnodes.append(scenes[0].add(gpu(m)))
  for j,node in enumerate(robotnodes):scenes[1].set_pose(node,g['poses_world'][k,j])
  panels=[[],[]]
  for vi,(_,viewname,_,_) in enumerate(VIEWS):
   for si,scene in enumerate(scenes):
    scene.set_pose(cameras[si],poses[vi]);scene.set_pose(lights[si],poses[vi]);rgb,_=renderer.render(scene,flags=pyrender.RenderFlags.SKIP_CULL_FACES);image=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    label=('刚冻结版 · 人手' if si==0 else 'Sharpa · 运动学重定向')+' | '+viewname
    note=f'源帧 {f} | 原动作时间 {(f-80)/30:.2f}s'+(' | 非物理执行' if si else '')
    panels[si].append(caption(image,label,note))
   image=np.hstack([panels[0][vi],panels[1][vi]]);compare[vi].add(image)
   if vi==1:
    slow.add(image)
    if int(f) in [80,136,148,240,324]:cv2.imwrite(str(OUT/f'oblique_{int(f):06d}.jpg'),image)
  human=np.vstack([np.hstack(panels[0][:2]),np.hstack(panels[0][2:])]);robot=np.vstack([np.hstack(panels[1][:2]),np.hstack(panels[1][2:])]);humanmovie.add(human);robotmovie.add(robot)
  if int(f)==240:cv2.imwrite(str(OUT/'human_four_views.jpg'),human);cv2.imwrite(str(OUT/'sharpa_four_views.jpg'),robot)
  if k%30==0:print('MULTIVIEW',int(f),flush=True)
 for writer in writers:writer.close()
 checks={}
 for writer in writers:
  n=0;times=[]
  with av.open(str(writer.path)) as c:
   rate=float(c.streams.video[0].average_rate)
   for frame in c.decode(video=0):
    assert (frame.width,frame.height)==(writer.width,writer.height);n+=1;times.append(float(frame.time))
  assert n==245 and rate==writer.fps and all(b>a for a,b in zip(times,times[1:]))
  checks[writer.path.name]={'frames':n,'fps':rate,'size':[writer.width,writer.height],'duration_s':n/rate,'all_frames_decoded':True,'sha256':sha(writer.path)}
 assert all(sha(p)==value for p,value in sources.items());assert all(sha(SNAP/x['file'])==x['sha256'] for x in manifest['files'])
 (OUT/'validation.json').write_text(json.dumps({'input_hashes':sources,'views':[{'name':v[1],'yaw_deg':v[2],'elevation_deg':v[3],'camera_world':pose.tolist()} for v,pose in zip(VIEWS,poses)],'camera_target_world_m':center.tolist(),'ortho_width_m':extent,'geometry_and_retarget_unchanged':True,'frozen_files_verified':len(manifest['files']),'videos':checks},ensure_ascii=False,indent=2));print(json.dumps(checks,indent=2))

if __name__=='__main__':main()

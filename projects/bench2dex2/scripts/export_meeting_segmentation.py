import os,sys,json,hashlib,argparse
from pathlib import Path
import cv2,numpy as np,torch,av
from PIL import Image,ImageDraw,ImageFont
ROOT=Path('/home/guagua/bench2dex2');sys.path.insert(0,str(ROOT/'third_party/sam2'))
from sam2.build_sam import build_sam2_video_predictor,build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
p=argparse.ArgumentParser();p.add_argument('view',choices=['oblique','side']);a=p.parse_args();view=a.view
video=ROOT/('data/raw/phone_stand_oblique.mov' if view=='oblique' else 'data/raw/phone_stand_side.qt')
source=ROOT/('runs/oblique_reconstruction/segmentation/masks.npz' if view=='oblique' else 'runs/reconstruction_components/segmentation/stride3/masks.npz')
hands=np.load(ROOT/f'outputs/phone_stand_{view}/hands_temporal.npz');seed=np.load(source)
out=ROOT/'runs/group_meeting_20261112'/view;out.mkdir(parents=True,exist_ok=True);jpg=out/'frames';jpg.mkdir(exist_ok=True)
cap=cv2.VideoCapture(str(video));count=0
while True:
 ok,im=cap.read()
 if not ok:break
 cv2.imwrite(str(jpg/f'{count:06d}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,95]);count+=1
cap.release();anchors={}
for k,i in enumerate(seed['frame_indices']):
 if i%30==0 or i==count-1:anchors[int(i)]=seed['masks'][k].copy()
ck=ROOT/'weights/sam2/sam2.1_hiera_tiny.pt';conf='configs/sam2.1/sam2.1_hiera_t.yaml'
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 if view=='oblique':
  independent=np.load(ROOT/'runs/oblique_reconstruction/segmentation_independent/masks.npz')
  # Only independently reviewed object masks condition the new oblique object track.
  for i in anchors:anchors[i][2]=False
  for k,i in enumerate(independent['frame_indices']):anchors[int(i)]=independent['masks'][k].copy()
  ip=SAM2ImagePredictor(build_sam2(conf,str(ck),device='cuda',apply_postprocessing=False))
  im=cv2.imread(str(jpg/'000000.jpg'));ip.set_image(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
  mm,ss,_=ip.predict(point_coords=np.array([[390,350],[565,465],[365,410],[620,485],[270,300],[760,450]],np.float32),point_labels=np.array([1,1,1,1,0,0]),box=np.array([290,305,710,535]),multimask_output=True)
  anchors[0][2]=mm[np.argmax(ss)];del ip
 model=build_sam2_video_predictor(conf,str(ck),device='cuda',apply_postprocessing=False)
 state=model.init_state(str(jpg),offload_video_to_cpu=True,offload_state_to_cpu=True)
 for i,masks in sorted(anchors.items()):
  for j in range(3):
   if j==2 and view=='oblique' and i!=0 and i not in set(independent['frame_indices'].tolist()):continue
   model.add_new_mask(state,frame_idx=i,obj_id=j+1,mask=masks[j])
 masks_out=np.zeros((count,3,540,960),bool)
 for i,ids,logits in model.propagate_in_video(state,start_frame_idx=0):
  pred=(logits[:,0]>0).cpu().numpy()
  for k,ident in enumerate(ids):masks_out[i,ident-1]=pred[k]
  for j in range(2):
   if not hands['detected'][i,j]:masks_out[i,j]=False
  # Keep visible ownership separate; a hand overlapping the object occludes it.
  overlap=masks_out[i,0]&masks_out[i,1]
  masks_out[i,1]&=~overlap
  masks_out[i,2]&=~masks_out[i,:2].any(0)
np.savez_compressed(out/'masks.npz',masks=masks_out,frame_indices=np.arange(count),timestamp_s=hands['timestamp_s'],class_names=np.array(['left_hand','right_hand','stand']))
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';f=ImageFont.truetype(font,27);small=ImageFont.truetype(font,20)
def banner(width,top,sub):
 im=Image.new('RGB',(width,90),(247,249,252));d=ImageDraw.Draw(im);d.text((20,8),top,font=f,fill=(26,40,55));d.text((20,49),sub,font=small,fill=(75,88,105));return np.array(im)[:,:,::-1].copy()
colors=np.array([[245,170,55],[95,125,235],[70,205,110]],np.uint8) # RGB
pair=av.open(str(out/'segmentation_comparison.mp4'),'w');ps=pair.add_stream('libx264',rate=30);ps.width=1920;ps.height=630;ps.pix_fmt='yuv420p';ps.options={'crf':'18','preset':'fast'}
single=av.open(str(out/'segmentation_overlay.mp4'),'w');vs=single.add_stream('libx264',rate=30);vs.width=960;vs.height=630;vs.pix_fmt='yuv420p';vs.options={'crf':'18','preset':'fast'}
cap=cv2.VideoCapture(str(video));thumbs=[]
for i in range(count):
 ok,im=cap.read();assert ok;overlay=im.copy()
 for j,m in enumerate(masks_out[i]):
  color=colors[j,::-1];overlay[m]=(overlay[m]*.58+color*.42).astype(np.uint8)
  contours,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(overlay,contours,-1,tuple(map(int,color)),1,cv2.LINE_AA)
 title=('斜前方' if view=='oblique' else '侧面')+f' · 手物分割   {hands["timestamp_s"][i]:.2f} 秒'
 top=banner(960,title,'橙：左手　蓝：右手　绿：支架｜SAM2.1 关键帧引导的逐帧传播')
 left=np.vstack([banner(960,'原始视频','与右侧使用同一帧；遮挡和画外区域仍有不确定性'),im]);right=np.vstack([top,overlay]);joined=np.hstack([left,right])
 for pkt in ps.encode(av.VideoFrame.from_ndarray(joined,format='bgr24')):pair.mux(pkt)
 for pkt in vs.encode(av.VideoFrame.from_ndarray(right,format='bgr24')):single.mux(pkt)
 if i in ([120,150,200,240,270,330,360] if view=='oblique' else [150,210,270,330,390,450,500]):
  cv2.imwrite(str(out/f'preview_{i:04d}.jpg'),joined);thumbs.append(cv2.resize(joined,(960,315)))
for writer,stream in [(pair,ps),(single,vs)]:
 for pkt in stream.encode():writer.mux(pkt)
 writer.close()
cap.release();cv2.imwrite(str(out/'contact_sheet.jpg'),np.vstack(thumbs))
(out/'report.json').write_text(json.dumps({'source_video':str(video),'source_sha256':hashlib.sha256(video.read_bytes()).hexdigest(),'frames':count,'fps':30,'method':'Official SAM2.1 tiny video propagation, anchored by prior inspected image-prediction masks; raw RGB decoded at source frames','anchors':sorted(anchors),'oblique_object_anchor_frames':[0,150,170,200,240,270,360] if view=='oblique' else None,'hand_missing_gate':'Zero when source tracker detected=false','limitations':['Predicted masks, not pixel ground truth.','Cropped wrists, finger occlusion and object boundaries may be inaccurate.','Masks from reviewed keyframes guide propagation; not independent semantic video understanding.'],'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2));print('DONE',view,count,flush=True)

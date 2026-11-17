"""BootsTAPIR full-clip tracks, preserving source timestamps and visibility.

These are image tracks, not 3D joints or articulated object poses. Sampling
includes separate hands and the visible stand; no rigid fit combines the links.
"""
import json, sys
from pathlib import Path
import av, cv2, numpy as np, torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'third_party/do-as-i-do/reconstruction/modules/tapnet'))
from tapnet.torch import tapir_model

def run():
    base=ROOT/'runs/official_components_reprocess'; out=base/'bootstapir';out.mkdir(parents=True,exist_ok=True)
    z=np.load(base/'sam3/masks.npz'); ids=z['frame_indices']; anchor=int(np.flatnonzero(ids==200)[0])
    frames=np.array([cv2.cvtColor(cv2.imread(str(base/f'sam3/frames/{k:06d}.jpg')),cv2.COLOR_BGR2RGB) for k in range(len(ids))])
    queries=[];classes=[]
    for c,m in enumerate(z['masks'][anchor]):
        d=cv2.distanceTransform(m.astype('uint8'),cv2.DIST_L2,5)
        support=d>3; yy,xx=np.indices(d.shape); nearest=np.full(d.shape,np.inf)
        for _ in range(16):
            y,x=np.unravel_index(d.argmax(),d.shape)
            if d[y,x]<2: break
            queries.append([anchor,y*256/540,x*256/960]);classes.append(c)
            if c==2:
                nearest=np.minimum(nearest,np.hypot(xx-x,yy-y)); d=nearest*support
            else:cv2.circle(d,(int(x),int(y)),14,0,-1)
    model=tapir_model.TAPIR(pyramid_level=1).cuda().eval()
    model.load_state_dict(torch.load(ROOT/'weights/remaining_hoi/bootstapir_checkpoint_v2.pt',weights_only=True,map_location='cpu'))
    video=torch.from_numpy(np.array([cv2.resize(f,(256,256)) for f in frames])).cuda().float()/127.5-1
    with torch.inference_mode():
        result=model(video[None],torch.tensor(queries,device='cuda',dtype=torch.float32)[None])
    tracks=result['tracks'][0].cpu().numpy()*[960/256,540/256]
    confidence=((1-result['occlusion'][0].sigmoid())*(1-result['expected_dist'][0].sigmoid())).cpu().numpy()
    visible=confidence>.5
    np.savez_compressed(out/'tracks.npz',tracks_xy=tracks,visibility=visible,confidence=confidence,frame_indices=ids,point_class=np.array(classes),class_names=z['class_names'],anchor_source_frame=200)
    colors=[(245,170,55),(95,125,235),(70,205,110)]
    with av.open(str(out/'point_tracks.mp4'),'w') as writer:
        stream=writer.add_stream('libx264',rate=30);stream.width=960;stream.height=540;stream.pix_fmt='yuv420p'
        for t,im in enumerate(frames):
            im=im.copy()
            for p,c in enumerate(classes):
                if visible[p,t] and np.isfinite(tracks[p,t]).all():
                    xy=tuple(np.rint(tracks[p,t]).astype(int));cv2.circle(im,xy,3,colors[c],-1)
                    for j in range(max(1,t-10),t+1):
                        if visible[p,j-1:j+1].all():cv2.line(im,tuple(np.rint(tracks[p,j-1]).astype(int)),tuple(np.rint(tracks[p,j]).astype(int)),colors[c],1)
            for packet in stream.encode(av.VideoFrame.from_ndarray(im,format='rgb24')):writer.mux(packet)
        for packet in stream.encode():writer.mux(packet)
    (out/'report.json').write_text(json.dumps({'method':'Official pinned BootsTAPIR, full clip at 256x256, confidence threshold 0.5','source_frames':ids.tolist(),'queries':len(queries),'visible_fraction_by_class':{str(c):float(visible[np.array(classes)==c].mean()) for c in set(classes)},'limitations':['Not 3D ground truth.','Hidden points are excluded from visualization.','Tracks not yet used to refit articulated CAD.']},indent=2))
    print('DONE',out,flush=True)
if __name__=='__main__':run()

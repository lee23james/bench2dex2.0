"""Run the pinned Do As I Do SAM3 tracker with explicit left/right/object IDs.

Reviewed SAM2 masks supply point prompts on ONE anchor frame only. Outputs
are SAM3 predictions, not independent annotations. Source frame IDs are retained.
"""
import argparse, json, sys
from pathlib import Path
import av, cv2, numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'third_party/do-as-i-do/reconstruction/modules/sam3'))

def run():
    p=argparse.ArgumentParser()
    p.add_argument('--start',type=int,default=80)
    p.add_argument('--end',type=int,default=324)
    p.add_argument('--anchor',type=int,default=200)
    p.add_argument('--output',type=Path,default=ROOT/'runs/official_components_reprocess/sam3')
    a=p.parse_args(); out=a.output; out.mkdir(parents=True,exist_ok=True)
    assert a.start <= a.anchor <= a.end
    ids=np.arange(a.start,a.end+1); frames=out/'frames'; frames.mkdir(exist_ok=True)
    cap=cv2.VideoCapture(str(ROOT/'data/raw/phone_stand_oblique.mov'))
    for i in range(a.end+1):
        ok, im=cap.read(); assert ok, i
        if i>=a.start: cv2.imwrite(str(frames/f'{i-a.start:06d}.jpg'),im)
    cap.release()
    seed=np.load(ROOT/'runs/group_meeting_20261112/oblique/masks.npz')
    k=int(np.flatnonzero(seed['frame_indices']==a.anchor)[0]); masks=seed['masks'][k]
    prompts=[]
    for side,m in enumerate(masks):
        dist=cv2.distanceTransform(m.astype('uint8'),cv2.DIST_L2,5)
        points=[]
        support=dist>4
        yy,xx=np.indices(dist.shape)
        score=dist.copy(); nearest=np.full(dist.shape,np.inf)
        for _ in range(8 if side==2 else 3):
            y,x=np.unravel_index(score.argmax(),score.shape)
            assert score[y,x]>1, 'Insufficient interior pixels for identity prompt'
            points.append([x/960,y/540])
            if side==2:
                # The stand has several separated links: spread foreground
                # prompts over the whole silhouette, not only the wide base.
                nearest=np.minimum(nearest,np.hypot(xx-x,yy-y))
                score=nearest*support
            else:
                cv2.circle(score,(int(x),int(y)),25,0,-1)
        labels=[1]*len(points)
        for other in range(3):
            if other==side:continue
            d=cv2.distanceTransform(masks[other].astype('uint8'),cv2.DIST_L2,5)
            y,x=np.unravel_index(d.argmax(),d.shape)
            points.append([x/960,y/540]); labels.append(0)
        prompts.append({'obj_id':side+1,'points':points,'labels':labels})
    (out/'prompts.json').write_text(json.dumps({'source_anchor':a.anchor,'prompts':prompts},indent=2))
    from sam3.model_builder import build_sam3_video_predictor
    pred=build_sam3_video_predictor(checkpoint_path=str(ROOT/'weights/manual_downloads/sam3/sam3.pt'),gpus_to_use=[0])
    result=np.zeros((len(ids),3,540,960),bool); seen=set()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        sid=pred.handle_request(dict(type='start_session',resource_path=str(frames)))['session_id']
        for prompt in prompts:
            pred.handle_request(dict(type='add_prompt',session_id=sid,frame_index=a.anchor-a.start,
                obj_id=prompt['obj_id'],points=torch.tensor(prompt['points']),point_labels=torch.tensor(prompt['labels'],dtype=torch.int32)))
        for r in pred.handle_stream_request(dict(type='propagate_in_video',session_id=sid)):
            i=r['frame_index']; o=r['outputs']; seen.add(i)
            for obj,m in zip(o['out_obj_ids'],o['out_binary_masks']):
                if int(obj) in [1,2,3]:result[i,int(obj)-1]=m
            if i%30==0:print('SAM3 source frame',int(ids[i]),flush=True)
        pred.handle_request(dict(type='close_session',session_id=sid)); pred.shutdown()
    assert len(seen)==len(ids),(len(seen),len(ids))
    overlap=result.sum(1)>1
    np.savez_compressed(out/'raw_masks.npz',masks=result,frame_indices=ids,class_names=seed['class_names'])
    result &= ~overlap[:,None]
    np.savez_compressed(out/'masks.npz',masks=result,frame_indices=ids,class_names=seed['class_names'])
    colors=np.array([[55,170,245],[235,125,95],[110,205,70]],np.uint8)
    with av.open(str(out/'segmentation_comparison.mp4'),'w') as writer:
        stream=writer.add_stream('libx264',rate=30);stream.width=1920;stream.height=540;stream.pix_fmt='yuv420p'
        for k,i in enumerate(ids):
            im=cv2.imread(str(frames/f'{k:06d}.jpg')); overlay=im.copy()
            for c in range(3):overlay[result[k,c]]=(overlay[result[k,c]]*.55+colors[c]*.45).astype('uint8')
            cv2.putText(overlay,f'SAM3 | source frame {i}',(20,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
            image=np.concatenate([im,overlay],axis=1)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image,format='bgr24')):writer.mux(packet)
        for packet in stream.encode():writer.mux(packet)
    report={'method':'Pinned Do As I Do SAM3 video predictor; one-frame point prompts from prior reviewed SAM2 masks',
        'source_frames':ids.tolist(),'anchor':a.anchor,'frames_processed':len(seen),
        'ambiguous_overlap_pixels':overlap.sum((1,2)).tolist(),'mask_area_pixels':result.sum((2,3)).tolist(),
        'limitations':['Prompts depend on previous masks.','Identity follows prompted instances, not inferred anatomical handedness.','Overlapping predictions excluded from fitting masks; raw predictions retained.']}
    (out/'report.json').write_text(json.dumps(report,indent=2));print('DONE',out,flush=True)

if __name__=='__main__':run()

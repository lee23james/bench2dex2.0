"""Decode deliverable videos, verify frozen inputs, and package review outputs."""
from pathlib import Path
import json,hashlib,zipfile,sys
import av,numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
    videos={'hand_comparison':('runs/final_comparison/old_vs_new.mp4',245),'hand_ablation':('runs/final_comparison/wilor_depth_ablation.mp4',245),'object_shapes':('runs/object_review/sam3d_vs_cad.mp4',180),'rigid_pilot':('runs/foundationpose_rigid_pilot/rigid_pilot.mp4',15)};validation={}
    for name,(relative,expected) in videos.items():
        p=ROOT/relative
        with av.open(str(p)) as c:
            rate=float(c.streams.video[0].average_rate);n=0;pts=[];sizes=set()
            for frame in c.decode(video=0):
                n+=1;pts.append(float(frame.time));sizes.add((frame.width,frame.height))
            assert n==expected and rate==30,(name,n,rate)
            assert all(b>a for a,b in zip(pts,pts[1:])),name
        validation[name]={'file':relative,'frames':n,'fps':rate,'duration_s':n/rate,'dimensions':list(sizes)[0],'all_frames_decoded':True,'timestamps_strictly_increasing':True,'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest()}
    snap=Path('/home/guagua/bench2dex2/runs/phone_stand_task_v1/snapshot');m=json.loads((snap/'manifest.json').read_text());bad=[r['file'] for r in m['files'] if hashlib.file_digest((snap/r['file']).open('rb'),'sha256').hexdigest()!=r['sha256']];assert not bad
    final={'date':'2026-11-14','status':'first_component_comparison_completed; full articulated paper reconstruction not completed','selection':'retain_original_frozen_baseline; new candidates do not show overall improvement','method_scope':'245-frame HAND comparison with shared CAD trajectory; actual SAM3D two single-frame generations and 15-frame rigid pose-estimation pilot','frozen_baseline':{'files_checked':len(m['files']),'mismatches':bad},'videos':validation}
    (ROOT/'runs/delivery_validation.json').write_text(json.dumps(final,ensure_ascii=False,indent=2))
    result=ROOT/'results';result.mkdir(exist_ok=True)
    files=[ROOT/'README.md',*list((ROOT/'scripts').glob('*.py')),*list((ROOT/'scripts').glob('*.sh')),*list((ROOT/'envs').glob('*')),*list((ROOT/'patches').glob('*.patch')),ROOT/'runs/delivery_validation.json',ROOT/'runs/frozen_baseline_check.json',ROOT/'weights/manifest.json',ROOT/'weights/wilor/verification.json']
    for d in ['final_comparison','object_review','foundationpose_rigid_pilot']:
        files.extend(p for p in (ROOT/'runs'/d).iterdir() if p.is_file() and p.suffix in ['.json','.mp4','.jpg','.npz'])
    for f in [80,240]:
        d=ROOT/f'runs/sam3d/frame_{f:06d}';files.extend([d/'object_canonical.glb',d/'object_camera.obj',d/'layout.npz',d/'report.json',d/'overlay.jpg'])
    for d in ['wilor','dyn_stage1','dyn_depth_moge1','depth_alignment']:
        files.extend(p for p in (ROOT/'runs'/d).glob('*.json'))
    archive=result/'adadex_hoi_comparison.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(set(files)):
            if p.is_file():z.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(json.dumps({'validation':validation,'frozen_files_verified':len(m['files']),'zip':str(archive),'zip_bytes':archive.stat().st_size},indent=2))
if __name__=='__main__':main()

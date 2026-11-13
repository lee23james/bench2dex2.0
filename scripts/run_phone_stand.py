"""Reproduce the explicitly provisional reference; use a new run directory."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reuse-hands',type=Path,help='Reuse an existing raw hand NPZ and its source-video provenance')
    a=p.parse_args();out=a.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit('Choose an empty output directory to preserve prior evidence')
    out.mkdir(parents=True,exist_ok=True)
    video=ROOT/'data/raw/phone_stand_side.qt';asset=ROOT/'assets/phone_stand_v5'
    hands=a.reuse_hands.resolve() if a.reuse_hands else out/'hands.npz'
    if a.reuse_hands:
        meta=json.loads(hands.with_suffix('.json').read_text())
        if meta.get('source_video_sha256')!=hashlib.sha256(video.read_bytes()).hexdigest():
            raise SystemExit('Reused hand track source-video hash is missing or mismatched')
    def run(module,*args):
        subprocess.run([sys.executable,str(ROOT/'src/bench2dex2'/module),*map(str,args)],check=True,cwd=ROOT)
    if not a.reuse_hands:
        run('hand_tracking.py','--video',video,'--model',ROOT/'weights/hand_landmarker.task','--output',hands)
    run('object_tracking.py','--video',video,'--asset',asset,'--annotations',ROOT/'configs/phone_stand_side_annotations.json','--output',out/'object_track.npz')
    run('assemble.py','--hands',hands,'--object',out/'object_track.npz','--output',out/'hoi_reference.npz','--video',video,'--asset',asset/'design.json')
    run('preview.py','--bundle',out/'hoi_reference.npz','--video',video,'--asset',asset,'--outdir',out)

if __name__=='__main__':main()

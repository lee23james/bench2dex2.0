"""Bind resumable predictions to their actual inputs and configuration."""
from common import *
import hashlib,json
root=OUT/'fastsam3d';execution=json.loads((root/'execution.json').read_text())
paths={'reference_mesh':OUT/'inputs/video_segmentation/masks/frame_000080_masks/stand/stand.obj','reference_layout':OUT/'inputs/video_segmentation/masks/frame_000080_masks/layout.json','velocity':OUT/'inputs/motion_stats.json','tracker_source':ROOT/'third_party/Fast-SAM3D/track_object.py'}
identity={'argv':execution['argv'],'hashes':{k:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for k,p in paths.items()}}
(root/'execution_identity.json').write_text(json.dumps(identity,indent=2));print('Input/config identity recorded')

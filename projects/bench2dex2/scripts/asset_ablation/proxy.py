"""Create deterministically decimated working meshes from the three SAM 3D exports."""
from pathlib import Path
import fast_simplification
import trimesh

out = Path(__file__).resolve().parents[2]/'runs/asset_source_ablation/visual'
for name in ['base','arm','tray']:
    mesh = trimesh.load(out/name/'camera.ply',process=False)
    verts,faces = fast_simplification.simplify(mesh.vertices,mesh.faces,target_count=12000)
    trimesh.Trimesh(verts,faces,process=False).export(out/name/'proxy.ply')

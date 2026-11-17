"""Create the photo-estimated asset with Blender; distances in meters, link-local axes."""
import json, math
from pathlib import Path
import bpy
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[2]
out = ROOT/'runs/asset_source_ablation/astra'
raw = json.loads((out/'response.txt').read_text())
p = {k:v*.001 for k,v in raw.items() if isinstance(v,(int,float))}
bpy.ops.wm.read_factory_settings(use_empty=True)
groups = {name:[] for name in ['base','arm','tray']}

def box(group,name,lo,hi,bevel):
    bpy.ops.mesh.primitive_cube_add(size=1)
    obj = bpy.context.object
    obj.name = name
    obj.location = [(a+b)/2 for a,b in zip(lo,hi)]
    obj.dimensions = [b-a for a,b in zip(lo,hi)]
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    modifier = obj.modifiers.new('Rounded edges','BEVEL')
    modifier.width = bevel
    modifier.segments = 5
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    groups[group].append(obj)

def barrel(group,name,x,width,z,r):
    bpy.ops.mesh.primitive_cylinder_add(vertices=48,radius=r,depth=width,location=(x,0,z),rotation=(math.pi/2,0,0))
    obj = bpy.context.object
    obj.name = name
    groups[group].append(obj)

def plate(group,name,x0,x1,width,z0,thickness,r):
    coords = []
    for x,y,start in [(x1-r,width/2-r,0),(x0+r,width/2-r,90),
                      (x0+r,-width/2+r,180),(x1-r,-width/2+r,270)]:
        for i in range(9):
            angle = math.radians(start+i*90/8)
            coords.append((x+r*math.cos(angle),y+r*math.sin(angle)))
    n = len(coords)
    verts = [(x,y,z) for z in [z0,z0+thickness] for x,y in coords]
    faces = [tuple(reversed(range(n))),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts,[],faces); mesh.update()
    obj = bpy.data.objects.new(name,mesh)
    bpy.context.collection.objects.link(obj); groups[group].append(obj)

L,W,H = p['base_length'],p['base_width'],p['base_thickness']
px,pz = p['lower_pivot_from_rear'],p['lower_pivot_height']
bar,r = p['hinge_barrel_width'],p['hinge_radius']
plate('base','Base plate',0,L,W,0,H,p['base_corner_radius'])
barrel('base','Lower hinge',px,bar,pz,r)
for sign in [-1,1]:
    y = sign*(bar*.42)
    box('base','Pivot support',(px-r,y-.003,H),(px+r,y+.003,pz+.002),.002)
arm = p['arm_hinge_distance']
aw,at = p['arm_width'],p['arm_thickness']
box('arm','Sleeve',(0,-aw/2,-at/2),(.62*arm,aw/2,at/2),.003)
box('arm','Inner arm',(.55*arm,-aw*.42,-at*.42),(arm,aw*.42,at*.42),.003)
barrel('arm','Upper hinge',arm,bar,0,r)
# At open pose positive x goes from the upper hinge towards the neck.
# Plate front is positive local z.
bottom = p['upper_axis_from_tray_bottom']
top = bottom-p['tray_length']
shoulder = bottom-p['tray_neck_length']
w,nw = p['tray_width'],p['tray_neck_width']
# The front face points down in the folded pose.
z = r
plate('tray','Main panel',top,shoulder,w,z,p['tray_thickness'],p['tray_corner_radius'])
plate('tray','Narrow neck',shoulder-.012,bottom,nw,z,p['tray_thickness'],.003)
for sign in [-1,1]:
    mid = sign*(nw/2+p['hook_width']/2-.001)
    yl,yh = mid-p['hook_width']/2,mid+p['hook_width']/2
    box('tray','Hook shelf',(bottom-.004,yl,z),(bottom+.001,yh,z+p['hook_reach']),.002)
    box('tray','Hook lip',(bottom-p['hook_lip_height'],yl,z+p['hook_reach']-.002),
        (bottom+.001,yh,z+p['hook_reach']+.002),.0015)
for group,objects in groups.items():
    bpy.ops.object.select_all(action='DESELECT')
    for obj in objects: obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    obj = bpy.context.object
    bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
    obj.name = group
    bpy.ops.wm.ply_export(filepath=str(out/f'{group}.ply'),export_selected_objects=True,export_triangulated_mesh=True,forward_axis='Y',up_axis='Z')
# Save an assembled inspection pose while retaining link-local standalone PLYs.
base,arm_obj,tray = [bpy.data.objects[n] for n in groups]
arm_obj.parent = base
arm_obj.location = (px,0,pz)
arm_obj.rotation_euler[1] = -math.radians(78)
tray.parent = arm_obj
tray.location = (arm,0,0)
tray.rotation_euler[1] = math.radians(110)
bpy.ops.wm.save_as_mainfile(filepath=str(out/'stand.blend'))
print('Blender',bpy.app.version_string)

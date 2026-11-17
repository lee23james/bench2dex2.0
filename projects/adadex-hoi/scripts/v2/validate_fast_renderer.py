from common import *
import torch,numpy as np,trimesh,json
os.environ['CONDA_PREFIX']='/home/guagua/bench2dex2/.cuda-build';sys.path.insert(0,str(ROOT/'third_party/Fast-SAM3D'))
import track_object as t
from pytorch3d.renderer import PerspectiveCameras,RasterizationSettings,MeshRenderer,SoftPhongShader,PointLights,MeshRasterizer
from PIL import Image
r=t.load_frame_result_from_layout(str(OUT/'inputs/video_segmentation/masks'),'stand',80);full=trimesh.load(OUT/'inputs/video_segmentation/masks/frame_000080_masks/stand/stand.obj',process=False);proxy=full.simplify_quadric_decimation(face_count=60000);K=np.load(OUT/'inputs/all_frames/000080_intrinsics.npy');K[0]/=960;K[1]/=540;K=torch.tensor(K,device='cuda',dtype=torch.float32);mask=np.array(Image.open(OUT/'inputs/video_segmentation/masks/frame_000080_masks/stand.png'))>0
arrays={};rows=[]
for name,mesh,bins in [('naive_full',full,0),('binned_full',full,64),('binned_proxy',proxy,64)]:
 cam=PerspectiveCameras(focal_length=torch.tensor([[K[0,0]*960,K[1,1]*540]],device='cuda'),principal_point=torch.tensor([[K[0,2]*960,K[1,2]*540]],device='cuda'),image_size=((540,960),),in_ndc=False,device='cuda')
 ren=MeshRenderer(MeshRasterizer(cameras=cam,raster_settings=RasterizationSettings(image_size=(540,960),blur_radius=0.,faces_per_pixel=1,bin_size=bins,max_faces_per_bin=512000)),SoftPhongShader(cameras=cam,lights=PointLights(device='cuda'),device='cuda'))
 alpha=t._render_silhouette(t._build_renderable_mesh(mesh,'cuda'),r,K,960,540,'cuda',renderer=ren);vis=alpha>.5;arrays[name]=vis
 rows.append({'name':name,'faces':len(mesh.faces),'pixels':int(vis.sum()),'reference_mask_iou':float((vis&mask).sum()/max(1,(vis|mask).sum()))})
assert np.array_equal(arrays['naive_full'],arrays['binned_full'])
agreement=(arrays['binned_full']&arrays['binned_proxy']).sum()/max(1,(arrays['binned_full']|arrays['binned_proxy']).sum())
assert agreement>.99,agreement
(OUT/'renderer_validation.json').write_text(json.dumps({'positive_cached_MoGe_intrinsics':K.cpu().tolist(),'binned_renderer_exact_binary_equivalence':True,'proxy_vs_full_silhouette_iou':float(agreement),'measurements':rows,'scope':'Reference-frame regression for renderer optimization; decimation is a documented rendering approximation.'},indent=2));print('Renderer validated',agreement,flush=True)

from common import *
import torch,numpy as np,trimesh
os.environ['CONDA_PREFIX']='/home/guagua/bench2dex2/.cuda-build';sys.path.insert(0,str(ROOT/'third_party/Fast-SAM3D'))
import track_object as t
from pytorch3d.renderer import PerspectiveCameras,RasterizationSettings,MeshRenderer,SoftPhongShader,PointLights,MeshRasterizer
r=t.load_frame_result_from_layout(str(OUT/'inputs/video_segmentation/masks'),'stand',80);mesh=trimesh.load(OUT/'inputs/video_segmentation/masks/frame_000080_masks/stand/stand.obj',process=False);M=t._build_renderable_mesh(mesh,'cuda');K=np.load(OUT/'inputs/all_frames/000080_intrinsics.npy');K[0]/=960;K[1]/=540;K=torch.tensor(K,device='cuda',dtype=torch.float32)
from PIL import Image
mask=np.array(Image.open(OUT/'inputs/video_segmentation/masks/frame_000080_masks/stand.png'))>0
for bins in [0,64,128]:
 cameras=PerspectiveCameras(focal_length=torch.tensor([[K[0,0]*960,K[1,1]*540]],device='cuda'),principal_point=torch.tensor([[K[0,2]*960,K[1,2]*540]],device='cuda'),image_size=((540,960),),in_ndc=False,device='cuda')
 renderer=MeshRenderer(MeshRasterizer(cameras=cameras,raster_settings=RasterizationSettings(image_size=(540,960),blur_radius=0.,faces_per_pixel=1,bin_size=bins,max_faces_per_bin=100000)),SoftPhongShader(cameras=cameras,lights=PointLights(device='cuda'),device='cuda'))
 from pytorch3d.transforms import quaternion_to_matrix
 from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform
 tf=compose_transform(r['scale'].cuda(),quaternion_to_matrix(r['rotation'].cuda()),r['translation'].cuda())
 points=tf.transform_points(M.verts_packed()[None])[0];screen=cameras.transform_points_screen(points)
 print('camera points bounds',points.amin(0).tolist(),points.amax(0).tolist(),'screen',screen.amin(0).tolist(),screen.amax(0).tolist(),flush=True)
 import time
 start=time.time()
 a=t._render_silhouette(M,r,K,960,540,'cuda',renderer=renderer);visible=a>.5
 print('seconds',time.time()-start,'bins',bins,'pixels',visible.sum(),'alpha',a.min(),a.max(),'iou',(visible&mask).sum()/max(1,(visible|mask).sum()),flush=True)

"""Fit two new articulated assets to the same 2-D observations, no old CAD inputs."""
from pathlib import Path
import json, sys
import cv2
import numpy as np
import trimesh
from scipy.optimize import least_squares, minimize
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from scipy.sparse import lil_matrix
from bench2dex2.articulated_feature_fit import track

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/asset_source_ablation'
HANDS = ROOT/'runs/articulated_temporal_reprocess/hawor/upstream_meshes_camera.npz'
MASKS = ROOT/'runs/official_components_reprocess/sam3/masks.npz'
TAP = ROOT/'runs/official_components_reprocess/bootstapir/tracks.npz'
NAMES = ['base','arm','tray']
FEATURES = ['shoulder_neg','shoulder_pos','bottom_neg','bottom_pos','hook_neg']
IDS = np.arange(80,325)
K = np.load(HANDS)['camera_K'][0].astype(float)
def project(x):
    uvz = x @ K.T
    return uvz[...,:2]/uvz[...,2:]
def ray(uv):
    return np.r_[uv,1.] @ np.linalg.inv(K).T
def unit(x):
    return x/np.linalg.norm(x)
def pose(R,t):
    T = np.eye(4)
    T[:3,:3],T[:3,3] = R,t
    return T
def transform(T,x):
    return x @ T[:3,:3].T + T[:3,3]
def ry(q):
    return Rotation.from_rotvec([0,q,0]).as_matrix()
def about(axis,pt,angle):
    R = Rotation.from_rotvec(axis*angle).as_matrix()
    return pose(R,pt-R@pt)
def moves(g,q):
    a,b = g['ref_q']-q
    arm = about(g['axis'],g['lower'],a)
    return [np.eye(4),arm,arm@about(g['axis'],g['upper'],b)]
def transformed(g,xyz,body,q):
    return transform(moves(g,q)[body],xyz)
def observed():
    # Only image coordinates/labels are retained. Never import historical body-local features.
    raw = json.loads((ROOT/'configs/phone_stand_oblique_annotations.json').read_text())
    ann = {'features':dict.fromkeys(FEATURES),'lk_radius_frames':raw['lk_radius_frames'],'keyframes':[]}
    for k in raw['keyframes']:
        ann['keyframes'].append({'frame':k['frame'],'points':{n:p for n,p in k['points'].items() if n in FEATURES}})
    cap = cv2.VideoCapture(str(ROOT/'data/raw/phone_stand_oblique.mov'))
    frames = []
    while True:
        ok,frame = cap.read()
        if not ok: break
        frames.append(frame)
    cap.release()
    xy,source,_ = track(frames,ann)
    held = np.array([raw['heldout_validation_keyframes'][0]['points'][n] for n in FEATURES])
    return xy,source,held
def robust_depth(uv,depth):
    x,y = np.rint(uv).astype(int)
    patch = depth[y-2:y+3,x-2:x+3]
    return np.nanmedian(patch)
def visual_register(name,mesh):
    """Fit a screen-plane similarity to the reference part silhouette, retaining inferred depth."""
    mask = cv2.imread(str(OUT/'visual'/name/'mask.png'),0)>0
    contours,_ = cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    border = max(contours,key=cv2.contourArea)[:,0].astype(float)
    p = project(mesh.vertices)
    bounds = np.rint(p).astype(int)
    fp = np.zeros((540,960),np.uint8)
    for tri in bounds[mesh.faces]:
        cv2.fillConvexPoly(fp,tri,1)
    contours,_ = cv2.findContours(fp,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    outline = max(contours,key=cv2.contourArea)[:,0].astype(float)
    from scipy.spatial import cKDTree
    tree = cKDTree(border)
    mid = p.mean(0)
    def fun(x):
        line = (outline-mid)*x[0]+mid+x[1:]
        d1 = tree.query(line)[0]
        d2 = cKDTree(line).query(border)[0]
        return np.mean(np.minimum(d1,18)**2)+np.mean(np.minimum(d2,18)**2)+100*(x[0]-1)**2
    fit = minimize(fun,[1,0,0],method='Powell',bounds=[(.85,1.18),(-32,32),(-32,32)])
    pixels = (p-mid)*fit.x[0]+mid+fit.x[1:]
    v = np.c_[pixels,np.ones(len(pixels))] @ np.linalg.inv(K).T * mesh.vertices[:,2,None]
    # Equivalent single 3-D affine mapping of the generated reference; no per-frame deformation.
    mesh.vertices = v
    return fit.x.tolist()
def nearest_ray(mesh,uv):
    for rad in [0,2,4,8,12,18]:
        rays = [ray(uv+[dx,dy]) for dx,dy in ([(0,0)] if not rad else [(rad,0),(-rad,0),(0,rad),(0,-rad),(rad,rad),(-rad,-rad)])]
        hits,indices,_ = mesh.ray.intersects_location(np.zeros((len(rays),3)),rays,multiple_hits=True)
        if len(hits):
            return hits[np.argmin(hits[:,2])]
    i = np.argmin(np.linalg.norm(project(mesh.vertices)-uv,axis=1))
    return mesh.vertices[i]
def geometry(name,xy):
    folder = OUT/name
    corners = np.array([[309,383],[465,487],[608,443],[424,353]],float)
    depth = np.load(ROOT/'runs/oblique_reconstruction/depth/frame_000360.npz')['depth_m']
    surface_uv = np.array([[315,382],[461,484],[603,442],[433,360]])
    xyz = np.array([ray(u)*robust_depth(u,depth) for u in surface_uv])
    world_x = unit(xyz[1]-xyz[0]+xyz[2]-xyz[3])
    up = unit(np.cross(world_x,xyz[3]-xyz[0]+xyz[2]-xyz[1]))
    axis = unit(np.cross(up,world_x))
    ref = xy[360]
    start = np.deg2rad([76,65])
    if name=='astra':
        p = {k:v*.001 for k,v in json.loads((folder/'response.txt').read_text()).items() if isinstance(v,(int,float))}
        L,W,H = p['base_length'],p['base_width'],p['base_thickness']
        rc = p['base_corner_radius']*.4
        basepts = np.array([[rc,-W/2+rc,H],[L-rc,-W/2+rc,H],[L-rc,W/2-rc,H],[rc,W/2-rc,H]])
        ok,r,t = cv2.solvePnP(basepts,corners,K,None)
        assert ok
        low = np.array([p['lower_pivot_from_rear'],0,p['lower_pivot_height']])
        high = np.array([p['arm_hinge_distance'],0,0])
        length = p['upper_axis_from_tray_bottom']
        z = p['hinge_radius']+p['tray_thickness']
        shoulder = length-p['tray_neck_length']
        wide,narrow = p['tray_width']/2,p['tray_neck_width']/2
        feats = np.array([[shoulder,-wide+.003,z],[shoulder,wide-.003,z],
                          [length,-narrow+.001,z],[length,narrow-.001,z],
                          [length-.002,-narrow-p['hook_width']+.001,z]])
        def init(x,q):
            C = pose(cv2.Rodrigues(x[:3])[0],x[3:6])
            U = C@pose(ry(-q[0]),low)
            V = U@pose(ry(np.pi-q[1]),high)
            return [C,U,V]
        def residual(x):
            mats = init(x,x[6:])
            fold = init(x,np.deg2rad([1,0]))
            return np.r_[((project(transform(mats[0],basepts))-corners)*1.6).ravel(),
                         (project(transform(mats[2],feats))-ref).ravel(),
                         (project(transform(fold[2],feats[-1]))-xy[80,-1]),
                         (project(transform(fold[1],high))-[560,448])*.65]
        x = least_squares(residual,np.r_[r.ravel(),t.ravel(),start],loss='soft_l1',f_scale=5).x
        C,U,V = mats = init(x,x[6:])
        meshes = [trimesh.load(folder/f'{n}.ply') for n in NAMES]
        for m,T in zip(meshes,mats):m.apply_transform(T)
        g = dict(axis=C[:3,1],lower=U[:3,3],upper=V[:3,3],ref_q=x[6:],features=transform(V,feats))
    else:
        meshes = [trimesh.load(folder/n/'proxy.ply') for n in NAMES]
        registration = {n:visual_register(n,m) for n,m in zip(NAMES,meshes)}
        (folder/'registration.json').write_text(json.dumps(registration,indent=2))
        feats = np.array([nearest_ray(meshes[2],uv) for uv in ref])
        lower = ray([377,343])*robust_depth([377,343],depth)
        # Upper hinge is hidden. Extrapolate the visible arm centerline behind the tray,
        # then fit the pivot using both open and folded frame image evidence.
        p1,p2 = [ray(uv)*robust_depth(uv,depth) for uv in ([380,328],[425,193])]
        upper0 = p1+1.52*(p2-p1)
        # Fit the unknown pivot along the arm using fold and multi-pose reprojections.
        key = [80,145,150,160,200,240,270,300]
        def trial(v):
            return dict(axis=axis,lower=lower,upper=p1+v[0]*(p2-p1),ref_q=v[1:3],features=feats)
        def residual(v):
            g = trial(v); out = [(v[0]-1.52)*7]
            fold = moves(g,np.deg2rad([1,0]))
            out.extend((project(transform(fold[1],g['upper']))-[560,448])*.8)
            for i,f in enumerate(key):
                q = np.deg2rad([1,0]) if i==0 else v[3+2*(i-1):3+2*i]
                pred = project(transformed(g,feats,2,q))
                good = np.isfinite(xy[f]).all(1)
                out.extend((pred[good]-xy[f,good]).ravel())
            return out
        initial = np.r_[1.52,start,np.tile(start,len(key)-1)]
        lowlim = np.r_[1.,np.zeros(len(initial)-1)]
        hilim = np.r_[2.6,np.full(len(initial)-1,2.75)]
        v = least_squares(residual,initial,bounds=(lowlim,hilim),loss='soft_l1',f_scale=4).x
        g = trial(v)
    for n,m in zip(NAMES,meshes):m.export(folder/f'ref_{n}.ply')
    np.savez(folder/'geometry.npz',**g)
    return g,meshes
def solve(g,meshes,xy,src):
    ids = IDS
    start = np.deg2rad([1.,0.])
    seed = start.copy()
    poses = np.full((len(ids),2),np.nan)
    for i,f in enumerate(ids):
        if f<=132:
            poses[i]=start
            continue
        good = np.isfinite(xy[f]).all(1)
        if good.sum()<2:continue
        def err(q):
            return (project(transformed(g,g['features'][good],2,q))-xy[f,good]).ravel()
        seed = least_squares(err,seed,bounds=([0,0],[2.75,2.75]),loss='soft_l1',f_scale=5).x
        poses[i]=seed
    for j in range(2):
        used = np.isfinite(poses[:,j])
        poses[:,j] = gaussian_filter1d(np.interp(ids,ids[used],poses[used,j]),1)
    tap = np.load(TAP)
    masks = np.load(MASKS)
    np.testing.assert_array_equal(tap['frame_indices'],ids)
    np.testing.assert_array_equal(masks['frame_indices'],ids)
    mask = masks['masks'][:,2]
    at = int(tap['anchor_source_frame'])-ids[0]
    mats = moves(g,poses[at])
    posed = [m.copy() for m in meshes]
    for m,T in zip(posed,mats):m.apply_transform(T)
    # Group image observations and nearest-surface contact anchors by body.
    local = list(g['features'])
    body = [2]*len(local)
    obs = [v for v in xy[ids].transpose(1,0,2)]
    weights = [np.where(s==1,1.55,np.where(s==2,1.,0.)) for s in src[ids].T]
    assoc = []
    for k in np.flatnonzero(tap['point_class']==2):
        uv = tap['tracks_xy'][k,at]
        hits = []
        for b,m in enumerate(posed):
            loc,_,_ = m.ray.intersects_location(np.zeros((1,3)),ray(uv)[None],multiple_hits=True)
            if len(loc):hits.append((loc[:,2].min(),b,loc[loc[:,2].argmin()]))
        if not hits:continue
        _,b,pt = min(hits,key=lambda row:row[0])
        sample = tap['tracks_xy'][k]
        pix = np.rint(sample).astype(int)
        valid = (pix[:,0]>=0)&(pix[:,0]<960)&(pix[:,1]>=0)&(pix[:,1]<540)
        valid &= mask[np.arange(len(ids)),np.clip(pix[:,1],0,539),np.clip(pix[:,0],0,959)]
        assoc.append((int(k),NAMES[b]))
        local.append(transform(np.linalg.inv(mats[b]),pt));body.append(b);obs.append(sample)
        weights.append(.70*valid*tap['visibility'][k]*tap['confidence'][k])
    local,body,obs,w = np.array(local),np.array(body),np.nan_to_num(obs),np.array(weights)
    # Small contact term from the frozen right thumb/index during the existing grasp window.
    # Ignore intervals without a nearby surface, keep the hand geometry strictly frozen.
    hands = np.load(HANDS)['joints_camera_m']
    tips = hands[:,1,[4,8]]
    target = np.zeros_like(tips)
    on = np.zeros(tips.shape[:2])
    for i,(f,q) in enumerate(zip(ids,poses)):
        T = moves(g,q)[2]
        local_tips = transform(np.linalg.inv(T),tips[i])
        pt,d,_ = trimesh.proximity.closest_point(meshes[2],local_tips)
        target[i]=pt
        on[i]=(d<.025)&(95<=f<=309)
    def prediction(points,b,q):
        a = g['ref_q']-q
        R1 = Rotation.from_rotvec(a[:,:1]*g['axis']).as_matrix()
        R2 = Rotation.from_rotvec(a[:,1:]*g['axis']).as_matrix()
        X = np.broadcast_to(points,(len(q),)+points.shape[-2:]).copy()
        if b==2:X = (X-g['upper'])@R2.transpose(0,2,1)+g['upper']
        if b>=1:X = (X-g['lower'])@R1.transpose(0,2,1)+g['lower']
        return X
    def residual(angles):
        q = angles.reshape(-1,2)
        pred = np.zeros((len(q),len(local),2))
        for b in range(3):
            sel=body==b
            if np.any(sel):pred[:,sel]=project(prediction(local[sel],b,q))
        uv = (pred-obs.transpose(1,0,2))*w.T[...,None]
        prior = (q-poses)*np.where(ids[:,None]<=132,170.,6.)
        contact = (prediction(target,2,q)-tips)*on[...,None]*120.
        rows = np.column_stack([uv.reshape(len(q),-1),prior,contact.reshape(len(q),-1)])
        return np.r_[rows.ravel(),(np.diff(q,n=2,axis=0)*150.).ravel()]
    n=len(ids); width=2*len(local)+8
    pattern = lil_matrix((n*width+(n-2)*2,n*2),dtype='int8')
    for i in range(n):pattern[i*width:(i+1)*width,2*i:2*i+2]=1
    for i in range(n-2):pattern[n*width+i*2:n*width+i*2+2,i*2:i*2+6]=1
    result = least_squares(residual,poses.ravel(),bounds=(0,2.75),jac_sparsity=pattern.tocsr(),
                           loss='soft_l1',f_scale=4,max_nfev=100)
    q = result.x.reshape(-1,2)
    return q,assoc,int(on.sum()),result.status

def main():
    xy,source,held = observed()
    for name in ['astra','visual']:
        g,meshes = geometry(name,xy)
        q,assoc,ncontact,status = solve(g,meshes,xy,source)
        T = np.array([moves(g,v) for v in q])
        np.savez_compressed(OUT/name/'trajectory.npz',frame_indices=IDS,part_T_from_reference=T,
                            angles_rad=q,frame_camera_K=K,part_names=NAMES)
        pred = project(transformed(g,g['features'],2,q[170-80]))
        (OUT/name/'fit.json').write_text(json.dumps(dict(heldout_frame=170,features=FEATURES,
            heldout_px=np.linalg.norm(pred-held,axis=1).tolist(),tapir_associations=assoc,
            candidate_contacts=ncontact,optimizer_status=int(status),reference_angles_deg=np.rad2deg(g['ref_q']).tolist(),
            ranges_deg=np.rad2deg([q.min(0),q.max(0)]).tolist()),indent=2))
        print(name,(OUT/name/'fit.json').read_text(),flush=True)
if __name__=='__main__':main()

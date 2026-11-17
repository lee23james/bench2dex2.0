"""Fit the old asset with the same observation weights, optimizer, and shared hands as A/B."""
from fit import *
sys.path.insert(0,str(ROOT/'scripts'))
from compare_hoi_methods import geometry as old_geometry

def main():
    out=OUT/'matched_cad'
    out.mkdir(exist_ok=True)
    _,design,fk,parts=old_geometry()
    raw=json.loads((ROOT/'configs/phone_stand_oblique_annotations.json').read_text())
    pts=np.array([raw['features'][n]['local_xyz_m'] for n in FEATURES])
    basepts=np.array(raw['calibration']['base_local_xyz_m'])
    corners=np.array(raw['calibration']['base_xy_px'],float)
    pivot=np.array([design['parameters']['pivot_x'],0,design['dimensions_m']['lower_pivot_height']])
    lowarm=design['kinematics']['lower_fold_elevation_deg']
    xy,source,held=observed()
    def mats(x,q):
        local=fk.pose_transforms(design,pivot,*np.r_[np.rad2deg(q)-[lowarm,0],0,0])
        C=pose(cv2.Rodrigues(x[:3])[0],x[3:6])
        return {n:C@T for n,T in local.items()}
    def residual(x):
        ref=mats(x,x[6:])
        fold=mats(x,np.deg2rad([1,0]))
        return np.r_[((project(transform(ref['base'],basepts))-corners)*1.6).ravel(),
                     (project(transform(ref['tray'],pts))-xy[360]).ravel(),
                     (project(transform(fold['tray'],pts[-1]))-xy[80,-1]),
                     (project(fold['tray'][:3,3])-[560,448])*.65]
    ok,r,t=cv2.solvePnP(basepts,corners,K,None)
    assert ok
    x=least_squares(residual,np.r_[r.ravel(),t.ravel(),np.deg2rad([76,65])],loss='soft_l1',f_scale=5).x
    ref=mats(x,x[6:])
    meshes=[]
    for n in NAMES:
        group=[]
        for part in parts:
            body=part['body']
            if body!=n and not (n=='tray' and body.startswith('hook')):continue
            mesh=part['mesh'].copy()
            mesh.apply_transform(ref[body])
            group.append(mesh)
        mesh=trimesh.util.concatenate(group)
        mesh.export(out/f'ref_{n}.ply')
        meshes.append(mesh)
    g=dict(axis=ref['base'][:3,1],lower=ref['arm'][:3,3],upper=ref['tray'][:3,3],
           ref_q=x[6:],features=transform(ref['tray'],pts))
    q,assoc,count,status=solve(g,meshes,xy,source)
    np.savez_compressed(out/'trajectory.npz',frame_indices=IDS,part_T_from_reference=np.array([moves(g,a) for a in q]),
                        angles_rad=q,frame_camera_K=K,part_names=NAMES)
    errors=np.linalg.norm(project(transformed(g,g['features'],2,q[170-80]))-held,axis=1)
    (out/'fit.json').write_text(json.dumps(dict(heldout_px=errors.tolist(),tapir_associations=assoc,
        candidate_contacts=count,optimizer_status=int(status)),indent=2))
if __name__=='__main__':main()

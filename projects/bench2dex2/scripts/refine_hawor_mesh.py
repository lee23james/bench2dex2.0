"""Regularized MANO repair using detector observations and weak contacts.

Preserves raw data and fixed object/camera inputs. Sampled SDF penalties do not
establish physical validity. In-frame observations are not visibility labels.
"""
from pathlib import Path
import argparse, json, hashlib, time
import numpy as np
import torch
from mesh_scene_config import (add_scene_args, load_scene, scene_path, contact_phase,
    keypoint_observation_masks, visible_mask_gate, provenance, print_dry_run)
from hand_collision import load_faces, mesh_edges, surface_samples, sample_sdf, collision_terms
ROOT = Path(__file__).resolve().parents[1]


def run(a):
    scene = load_scene(a.scene_config)
    a.input = scene_path(scene, 'mano_raw', a.input)
    a.output = Path(a.output).resolve() if a.output is not None else scene_path(scene, 'mano_fitted').parent
    tracker_path = scene_path(scene, 'tracker', a.tracker)
    target_path = scene_path(scene, 'contact_targets', a.contact_targets)
    checkpoint = scene_path(scene, 'checkpoint', a.checkpoint)
    directory = scene_path(scene, 'asset_sdf', a.asset_sdf) if a.collision_weight > 0 else None
    if a.initialize:
        a.initialize = Path(a.initialize).resolve()
    if a.dry_run:
        return print_dry_run(scene, dict(input=a.input, output=a.output, tracker=tracker_path,
            contact_targets=target_path, checkpoint=checkpoint, asset_sdf=directory,
            initialize=a.initialize, hand_faces=a.hand_faces), iterations=a.iterations,
            contact_weight=a.contact_weight, collision_weight=a.collision_weight,
            collision_margin_m=a.collision_margin)
    if a.iterations < 1 or min(a.contact_weight, a.collision_weight, a.collision_margin,
            a.reprojection_slack_px, a.contact_slack_m, a.regression_fraction) < 0:
        raise ValueError('Positive iterations and nonnegative weights/tolerances required')
    destination = (a.output / 'hand_meshes_camera.npz').resolve()
    if destination in {a.input.resolve(), a.initialize}:
        raise ValueError('Output must preserve raw and initialization bundles')
    from smplx.lbs import batch_rodrigues
    from infer_hawor_mesh import CheckpointMANO, load_official_state, project
    if a.left_masks and a.collision_weight<=0:
        raise ValueError('Mask fitting requires topology from the enabled collision pipeline')
    if a.left_root_max_deg is not None and not 0<=a.left_root_max_deg<=180:
        raise ValueError('Root rotation trust limit must be in [0,180] degrees')
    if min(a.left_keypoint_weight,a.left_silhouette_weight,a.left_accel_weight,a.left_speed_weight,a.pose_accel_weight,a.pose_speed_weight)<0:
        raise ValueError('Observation and temporal weights must be nonnegative')
    source_provenance = provenance(scene, dict(left_masks=a.left_masks,observation_masks=a.observation_masks,input=a.input, initialize=a.initialize,
        tracker=tracker_path, contact_targets=target_path, checkpoint=checkpoint,
        hand_faces=a.hand_faces, contact_report=target_path.with_suffix('.json'),
        sdf_report=directory/'report.json' if directory else None,
        sdf_transforms=directory/'transforms.npz' if directory else None), __file__)
    torch.set_num_threads(4)
    device = torch.device(a.device)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.3, device)
    torch.manual_seed(a.seed)
    start = time.time()
    raw = dict(np.load(a.input)); idx = raw['frame_indices']; n = len(idx)
    if not n or len(np.unique(idx)) != n or np.any(np.diff(idx) <= 0):
        raise ValueError('Input frames must be nonempty, unique and increasing')
    tracker = np.load(tracker_path); target = np.load(target_path)
    if not np.array_equal(target['frame_indices'], idx):
        raise ValueError('Contact targets/input frame indices differ')
    expected = np.array([[contact_phase(scene, i, s) is not None for s in range(2)] for i in idx])
    if not np.array_equal(target['active'], expected):
        raise ValueError('Contact phases changed; regenerate targets')
    if 'body_names' in target:
        for k, frame in enumerate(idx):
            for s in range(2):
                phase = contact_phase(scene, frame, s)
                if phase and target['body_names'][k, s] != phase['body']:
                    raise ValueError('Contact body changed; regenerate targets')
    state = load_official_state(checkpoint); mano = CheckpointMANO(state).to(device)
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)
    rot0 = tensor(np.stack([raw[f'{s}_rotmat_canonical_right'] for s in ('left', 'right')], 1))
    shape0 = np.stack([raw[f'{s}_betas'] for s in ('left', 'right')], 1)
    shape = tensor(np.tile(np.median(shape0, axis=0)[None], (n, 1, 1)))
    trans0 = tensor(np.stack([raw[f'{s}_translation_camera_m'] for s in ('left', 'right')], 1))
    observation = tracker['image_xy_px'][idx]
    size = raw.get('image_size_wh', tracker['image_size_wh'] if 'image_size_wh' in tracker else scene.get('image_size_wh'))
    if size is None:
        import cv2
        cap = cv2.VideoCapture(str(scene_path(scene, 'video')))
        size = [cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)]; cap.release()
    width, height = np.asarray(size, float).reshape(2)
    ambiguous = np.asarray(raw.get('hand_identity_ambiguous', np.zeros(n, bool)), bool)
    if 'hand_identity_ambiguous' in tracker:
        ambiguous = ambiguous | tracker['hand_identity_ambiguous'][idx]
    hand_valid = np.asarray(raw.get('valid', np.ones((n, 2), bool)), bool).copy()
    if 'detected' in tracker:
        hand_valid &= tracker['detected'][idx]
    in_frame, observed = keypoint_observation_masks(observation, (width, height), ambiguous, hand_valid)
    if a.observation_masks:
        import cv2
        archive=np.load(a.observation_masks);mask_data=archive['masks'];lookup={int(f):i for i,f in enumerate(archive['frame_indices'])}
        if list(archive['class_names'])!=['left_hand','right_hand','stand']:raise ValueError('Explicit hand mask identities required')
        for k,frame in enumerate(idx):
            if int(frame) not in lookup:observed[k]=False;continue
            for s in range(2):
                observed[k,s]&=visible_mask_gate(observation[k,s],mask_data[lookup[int(frame)],s],tolerance_px=8)
    obs = tensor(np.nan_to_num(observation)); weights = tensor(observed)
    weights[:,0]*=a.left_keypoint_weight
    silhouette_fields=None;silhouette_targets=None
    if a.left_masks:
        import cv2
        archive=np.load(a.left_masks)
        if list(archive['class_names'])!=['left_hand','right_hand','stand']:
            raise ValueError('Expected explicit left_hand/right_hand/stand mask order')
        all_masks=archive['masks'];mask_frames=archive['frame_indices'];mapping={int(f):i for i,f in enumerate(mask_frames)}
        rng=np.random.default_rng(2026);fields_2d=[];target_pixels=[];mask_active=[]
        for frame in idx:
            masks=all_masks[mapping[int(frame)]];skin=masks[0].astype(np.uint8);allowed=np.logical_or(masks[0],masks[2]).astype(np.uint8)
            fields_2d.append(cv2.distanceTransform(1-allowed,cv2.DIST_L2,5))
            yy,xx=np.nonzero(skin);rows=rng.choice(len(xx),64,replace=len(xx)<64) if len(xx) else np.zeros(64,int)
            mask_active.append(bool(len(xx)))
            target_pixels.append(np.stack([xx[rows],yy[rows]],-1) if len(xx) else np.zeros((64,2)))
        silhouette_fields=tensor(np.array(fields_2d))[:,None]
        silhouette_targets=tensor(np.array(target_pixels))
        silhouette_active=tensor(mask_active)
        del all_masks

    K = tensor(raw['camera_K'])[:, None]
    targets = tensor(target['points_camera_m']); active = tensor(target['active'])
    if not torch.isfinite(targets).all():
        raise ValueError('Contact targets must be finite, including inactive entries')
    mirror = tensor([[-1, 1, 1], [1, 1, 1]])[None, :, None]
    with torch.no_grad():
        flat = rot0.reshape(-1, 16, 3, 3)
        check = mano(global_orient=flat[:, :1], hand_pose=flat[:, 1:], betas=tensor(shape0).reshape(-1, 10))
        reproduced = check.vertices.reshape(n, 2, 778, 3)*mirror + trans0[:, :, None]
        roundtrip = float((reproduced-tensor(raw['vertices_camera_m'])).abs().max())
        if roundtrip > 1e-5:
            raise ValueError(f'Raw MANO roundtrip mismatch: {roundtrip}')
    delta = torch.nn.Parameter(torch.zeros((n, 2, 16, 3), device=device))
    translation = torch.nn.Parameter(torch.zeros_like(trans0))
    init = None
    if a.initialize:
        init = dict(np.load(a.initialize))
        if not np.array_equal(init['frame_indices'], idx):
            raise ValueError('Initialization frames differ from raw input')
        with torch.no_grad():
            delta.copy_(tensor(init['refinement_axis_angle_delta_rad']))
            translation.copy_(tensor(init['refinement_translation_delta_m']))
    fields = []; sdf_report = None; spacing = {}; faces = edges = None
    if directory:
        sdf_report = json.loads((directory/'report.json').read_text())
        if sdf_report.get('positive_inside') is not True:
            raise ValueError('Expected positive-inside body-local SDF')
        transforms = np.load(directory/'transforms.npz')
        if not np.array_equal(transforms['frame_indices'], idx):
            raise ValueError('SDF transform frames differ')
        world_T = tensor(transforms['world_T_camera'])
        faces = load_faces(a.hand_faces, (mano, state, raw)).to(device)
        edges = mesh_edges(faces)
        for body, name in enumerate(transforms['body_names']):
            field = np.load(directory/f'{name}.npz')
            data = field['sdf_m']; lo = field['lo']; hi = field['hi']
            if data.ndim != 3 or min(data.shape) < 2 or not np.all(hi > lo) or not np.isfinite(data).all():
                raise ValueError(f'Invalid SDF: {name}')
            spacing[str(name)] = ((hi-lo)/(np.array(data.shape[::-1])-1)).tolist()
            fields.append((tensor(data), tensor(lo), tensor(hi), tensor(transforms['body_T_camera'][:, body])))
    opt = torch.optim.Adam([{'params': [delta], 'lr': .008}, {'params': [translation], 'lr': .001}])
    def geometry():
        effective_delta=delta
        if a.lock_left_root or a.lock_finger_pose:
            mask=torch.ones_like(delta)
            if a.lock_left_root:mask[:,0,0]=0
            if a.lock_finger_pose:mask[:,:,1:]=0
            effective_delta=delta*mask
        R = batch_rodrigues(effective_delta.reshape(-1, 3)).reshape(n, 2, 16, 3, 3) @ rot0
        flat = R.reshape(-1, 16, 3, 3)
        result = mano(global_orient=flat[:, :1], hand_pose=flat[:, 1:], betas=shape.reshape(-1, 10))
        offset = (trans0+translation)[:, :, None]
        v = result.vertices.reshape(n, 2, 778, 3)*mirror + offset
        j = result.joints.reshape(n, 2, 21, 3)*mirror + offset
        uv = torch.einsum('nsij,nsvj->nsvi', K.expand(-1, 2, -1, -1), j)
        return v, j, uv[..., :2]/uv[..., 2:3].clamp_min(.05), R
    def evaluate():
        v, j, uv, R = geometry()
        xy = torch.nn.functional.smooth_l1_loss(uv/8, obs/8, reduction='none').sum(-1)
        repro = (xy*weights).sum()/weights.sum().clamp_min(1)
        pose = delta[:, :, 1:].square().mean()/.35**2 + .15*delta[:, :, 0].square().mean()/.5**2
        prior = translation.square().mean()/.06**2
        # Normalize acceleration for source-frame gaps; nominal unit is one frame.
        gaps = tensor(np.diff(idx))[:, None, None, None]
        velocity = (j[1:]-j[:-1])/gaps
        accel = ((velocity[1:]-velocity[:-1])/((gaps[1:]+gaps[:-1])/2)).square().mean()/.004**2 if n >= 3 else j.sum()*0
        # A reviewed support phase may use stronger left temporal consistency.
        # This is a regularizer, not measured static-hand ground truth.
        left_accel=((velocity[1:,0]-velocity[:-1,0])/((gaps[1:,0]+gaps[:-1,0])/2)).square().mean()/.004**2 if n>=3 else j.sum()*0
        phase_pair=active[1:,0]*active[:-1,0]
        left_speed=(velocity[:,0].square().mean((1,2))*phase_pair).sum()/phase_pair.sum().clamp_min(1)/.004**2
        tips = j[:, :, [4, 8, 12, 16, 20]]
        d = torch.cdist(tips.reshape(n*2, 5, 3), targets.reshape(n*2, -1, 3)).amin(-1).reshape(n, 2, 5)
        contact = torch.stack((d[:, 0].amin(-1), d[:, 1, :2].mean(-1)), 1)
        contact_loss = ((contact/.012).square()*active).sum()/active.sum().clamp_min(1)
        collision = table = v.sum()*0
        mean = worst = collision
        depth = v[..., 0]*0
        if fields:
            points = surface_samples(v, faces, edges)
            signed = torch.full_like(points[..., 0], -torch.inf)
            for field, lo, hi, T in fields:
                local = torch.einsum('nij,nsvj->nsvi', T[:, :3, :3], points)+T[:, None, None, :3, 3]
                signed = torch.maximum(signed, sample_sdf(local, field, lo, hi))
            collision, mean, worst, depth = collision_terms(signed, a.collision_margin)
            world = torch.einsum('nij,nsvj->nsvi', world_T[:, :3, :3], points)+world_T[:, None, None, :3, 3]
            table, _, _, _ = collision_terms(float(scene.get('table_z_m', 0.))-world[..., 2], .0005, .005)
        silhouette=v.sum()*0
        if silhouette_fields is not None:
            projected=torch.einsum('nij,nvj->nvi',K[:,0],surface_samples(v[:,0],faces,edges))
            xy=projected[...,:2]/projected[...,2:3].clamp_min(.05)
            grid=xy/tensor([width-1,height-1])*2-1
            distance=torch.nn.functional.grid_sample(silhouette_fields,grid[:,None],align_corners=True,padding_mode='border').reshape(n,-1)
            in_image=(grid.abs()<=1).all(-1)*silhouette_active[:,None]
            outside=(distance.square()*in_image).sum()/in_image.sum().clamp_min(1)/100
            # Finite surface projection coverage, not an exact rasterized silhouette.
            coverage=(torch.cdist(silhouette_targets,xy).amin(-1).square().mean(-1)*silhouette_active).sum()/silhouette_active.sum().clamp_min(1)/100
            silhouette=outside+coverage
        # Chordal SO(3) temporal costs on ALL finger rotations, avoiding axis-angle
        # wrap discontinuities and finger motion hidden by stable wrist positions.
        rgaps=tensor(np.diff(idx))[:,None,None,None,None]
        rv=(R[1:]-R[:-1])/rgaps
        pose_speed=rv.square().mean()/.05**2 if n>=2 else R.sum()*0
        pose_accel=((rv[1:]-rv[:-1])/((rgaps[1:]+rgaps[:-1])/2)).square().mean()/.04**2 if n>=3 else R.sum()*0
        return dict(pose_speed=pose_speed,pose_accel=pose_accel,silhouette=silhouette,v=v, j=j, uv=uv, R=R, repro=repro, pose=pose, prior=prior,
                    accel=accel, contact=contact, contact_loss=contact_loss,
                    collision=collision, collision_mean=mean, collision_worst=worst,
                    table=table, depth=depth, left_accel=left_accel,left_speed=left_speed)
    def stats(e):
        error = (e['uv']-obs).norm(dim=-1)
        result = {}
        for s, name in enumerate(('left', 'right')):
            p = error[:, s][weights[:, s].bool()]
            c = e['contact'][:, s][active[:, s].bool()]*1000
            result[name] = {}
            for key, values in (('reprojection_px', p), ('contact_hypothesis_mm', c)):
                result[name][key] = ([float(values.mean()), float(torch.quantile(values, .95))]
                                     if values.numel() else None)
        result['silhouette_loss']=float(e['silhouette'])
        result['pose_speed_loss']=float(e['pose_speed']);result['pose_accel_loss']=float(e['pose_accel'])
        result['collision_loss'] = float(e['collision'])
        result['table_loss'] = float(e['table'])
        result['left_accel_loss']=float(e['left_accel']);result['left_speed_loss']=float(e['left_speed'])
        result['max_margin_violation_mm'] = float(e['depth'].max()*1000)
        return result
    def objective(e,cw,factor=1.):
        return (e['repro']+.10*e['pose']+.08*e['prior']+.18*e['accel']+
                a.pose_speed_weight*e['pose_speed']+a.pose_accel_weight*e['pose_accel']+
                cw*e['contact_loss']+a.left_silhouette_weight*e['silhouette']+
                a.left_accel_weight*e['left_accel']+a.left_speed_weight*e['left_speed']+
                factor*a.collision_weight*e['collision']+2*e['table'])
    def acceptable(candidate, baseline):
        for name in ('left', 'right'):
            for key, slack in (('reprojection_px', a.reprojection_slack_px),
                               ('contact_hypothesis_mm', a.contact_slack_m*1000)):
                base = baseline[name][key]; current = candidate[name][key]
                if base is not None and any(x > b*(1+a.regression_fraction)+slack for x, b in zip(current, base)):
                    return False
        return True
    with torch.no_grad():
        initial = evaluate()
        if init is not None and float((initial['v']-tensor(init['vertices_camera_m'])).abs().max()) > 1e-5:
            raise ValueError('Initialization does not reproduce supplied mesh with raw parameters/shared shape')
        baseline = stats(initial)
    best_stats = baseline; best_score = float(objective(initial,a.contact_weight))
    best_delta = delta.detach().clone(); best_translation = translation.detach().clone()
    selected = 0; rejected = 0; eligible = 0; history = []
    del initial
    # 10% initialization settling, 30% collision ramp, 60% full repair.
    warm = int(a.iterations*.1); ramp_end = max(warm+1, int(a.iterations*.4))
    for it in range(a.iterations+1):
        e = evaluate()
        factor = min(1., max(0., (it-warm)/max(1, ramp_end-warm)))
        cw = a.contact_weight if a.initialize or it >= a.iterations//2 else 0.
        loss = objective(e,cw,factor)
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite objective at iteration {it}; no output written')
        with torch.no_grad():
            current = stats(e)
            allowed = acceptable(current, baseline)
            if it >= ramp_end:
                eligible += 1
                rejected += int(not allowed)
                score = float(objective(e,a.contact_weight))
                reference = best_score
                if allowed and score < reference:
                    best_score = score; best_stats = current; selected = it
                    best_delta = delta.detach().clone(); best_translation = translation.detach().clone()
            if it % 50 == 0 or it == a.iterations:
                item = dict(iteration=it, total=float(loss), collision_factor=factor,
                    contact_weight=cw, admissible=allowed, metrics=current)
                history.append(item); print(json.dumps(item), flush=True)
        if it < a.iterations:
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_([delta, translation], 10)
            opt.step()
            if a.left_root_max_deg is not None:
                with torch.no_grad():
                    root_delta=delta[:,0,0];limit=float(a.left_root_max_deg)*np.pi/180
                    root_delta.mul_((limit/root_delta.norm(dim=-1).clamp_min(1e-8)).clamp_max(1)[:,None])
        del e, loss
    with torch.no_grad():
        delta.copy_(best_delta); translation.copy_(best_translation)
        v, j, uv, R = [x.cpu().numpy() for x in geometry()]
    out = dict(raw)
    out.update(vertices_camera_m=v, joints_camera_m=j,
        refinement_translation_delta_m=translation.detach().cpu().numpy(),
        refinement_axis_angle_delta_rad=delta.detach().cpu().numpy(),
        contact_hypothesis_active=target['active'], refinement_keypoint_in_frame=in_frame,
        refinement_observation_used=observed, image_size_wh=np.array([width, height], int))
    for s, name in enumerate(('left', 'right')):
        out[f'{name}_vertices_camera_m'] = v[:, s]; out[f'{name}_joints_camera_m'] = j[:, s]
        out[f'{name}_vertices_image_xy_px'] = project(v[:, s], raw['camera_K'])
        out[f'{name}_joints_image_xy_px'] = uv[:, s]
        out[f'{name}_rotmat_canonical_right'] = R[:, s]
        out[f'{name}_betas'] = shape[:, s].cpu().numpy()
        out[f'{name}_translation_camera_m'] = (trans0+translation)[:, s].detach().cpu().numpy()
        if f'{name}_weak_perspective_cam' in out:
            out[f'{name}_raw_weak_perspective_cam'] = out.pop(f'{name}_weak_perspective_cam')
    out['valid'] = np.isfinite(v).all((2, 3)) & (v[..., 2] > 0).all(2)
    for s, name in enumerate(('left', 'right')):
        out[f'{name}_valid'] = out['valid'][:, s]
    if faces is not None:
        out['faces'] = faces.cpu().numpy()
    report = dict(method=__doc__, input=str(a.input), initialize=str(a.initialize) if a.initialize else None,
        input_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(), iterations=a.iterations,
        elapsed_s=time.time()-start, seed=a.seed, device=str(device),
        contact_weight=a.contact_weight, collision_weight=a.collision_weight,pose_accel_weight=a.pose_accel_weight,pose_speed_weight=a.pose_speed_weight,observation_masks=str(a.observation_masks),
        left_accel_weight=a.left_accel_weight,left_speed_weight=a.left_speed_weight,lock_left_root=a.lock_left_root,lock_finger_pose=a.lock_finger_pose,left_root_max_deg=a.left_root_max_deg,left_keypoint_weight=a.left_keypoint_weight,left_silhouette_weight=a.left_silhouette_weight,left_masks=str(a.left_masks),
        collision_margin_m=a.collision_margin, collision_field_spacing_xyz_m=spacing,
        sdf_report=sdf_report, raw_parameter_mesh_roundtrip_max_error_m=roundtrip,
        frame_count=n, source_frame_range=[int(idx[0]), int(idx[-1])],
        sampling='Vertices, unique edge midpoints and face centroids; equal sample weighting',
        selection=dict(selected_iteration=selected, eligible_candidates=eligible, rejected_candidates=rejected,
            objective='Same full weighted objective as optimization at full collision weight; initialization fallback',
            guard='Per hand mean and p95 detector disagreement and active contact-hypothesis distance',
            allowed_fractional_increase=a.regression_fraction, reprojection_slack_px=a.reprojection_slack_px,
            contact_slack_m=a.contact_slack_m, baseline=baseline, selected=best_stats,
            final_iterate=current, statistic_order=['mean', 'p95']),
        observation_mask='Finite, in frame, nonambiguous identity, raw valid and detected if available; not visibility ground truth',
        observation_used_counts_by_hand=observed.sum((0, 2)).tolist(), history=history,
        limitations=['No ground truth hand pose or camera calibration; fixed camera/object inputs.',
            'Optional left root trust region is a raw-network prior, not measured orientation.',
            'Optional mask fit uses projected surface samples, not exact differentiable rasterization; mask overlap is a fitting metric when enabled.',
            'Contact phases/fingers are hypotheses. Selection thresholds express a tradeoff, not truth.',
            'SDF spacing is computed from grid bounds/shape; sdf_report retains generator target spacing.',
            'Dense samples can still miss intersections, especially geometry absent from a coarse field.',
            'No exact triangle audit, self-collision, hand-hand collision, forces or physical-validity certification.',
            'Table is an assumed plane; unknown object hook angles retain supplied nominal geometry.'],
        **source_provenance)
    a.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **out)
    (a.output/'refinement_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report['selection'], indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); add_scene_args(p)
    for name in ('input', 'output', 'tracker', 'contact-targets', 'checkpoint', 'asset-sdf', 'initialize', 'hand-faces'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--device', default='cuda:0'); p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--iterations', type=int, default=250)
    p.add_argument('--left-root-max-deg',type=float)
    p.add_argument('--left-masks',type=Path)
    p.add_argument('--left-keypoint-weight',type=float,default=1.)
    p.add_argument('--left-silhouette-weight',type=float,default=0.)
    p.add_argument('--lock-left-root',action='store_true',help='Preserve per-frame raw-network left wrist rotation; requires matching initialization')
    p.add_argument('--lock-finger-pose',action='store_true',help='HOI ablation: optimize only whole-hand rigid pose; preserve network finger joint rotations')
    p.add_argument('--left-accel-weight',type=float,default=0.)
    p.add_argument('--left-speed-weight',type=float,default=0.)
    p.add_argument('--pose-accel-weight',type=float,default=0.)
    p.add_argument('--pose-speed-weight',type=float,default=0.)
    p.add_argument('--observation-masks',type=Path,help='Gate 2D landmarks by predicted visible hand masks, with 8px tolerance; not ground truth visibility')
    p.add_argument('--contact-weight', type=float, default=.06)
    p.add_argument('--collision-weight', type=float, default=0.)
    p.add_argument('--collision-margin', type=float, default=.0005, help='Requested outside clearance in metres')
    p.add_argument('--regression-fraction', type=float, default=.15)
    p.add_argument('--reprojection-slack-px', type=float, default=2.)
    p.add_argument('--contact-slack-m', type=float, default=.002)
    run(p.parse_args())

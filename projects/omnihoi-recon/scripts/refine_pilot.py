"""Alternating image-order/contact refinement for each input frame.

Paper-guided articulated adaptation, not a claim of exact unpublished code.
Additional silhouette/pose/placement trust priors are explicit. Numerical
crossing repair is audited with line-search/rollback; failures are preserved.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from smplx.lbs import batch_rodrigues
import trimesh
from omnihoi_recon.common import config, save_json
from omnihoi_recon.geometry import Asset
from omnihoi_recon.mano import load_mano, run_mano
from omnihoi_recon.rasterize import Rasterizer
from omnihoi_recon.sdf import SceneSDF
from omnihoi_recon.repair import repair_crossings, crossing_state
from omnihoi_recon.contact import attraction_energy, enclosure_area_proxy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="pilot_v1")
    p.add_argument("--initial", choices=["dense", "raw", "trusted", "coarse"], default="dense")
    p.add_argument("--contact-model", choices=["legacy", "paper_proxy"], default="legacy")
    p.add_argument("--keyframes", help="Run-relative NPZ containing per-hand keyframe_mask")
    a = p.parse_args()
    cfg = config()
    run = ROOT / "runs" / a.run
    out = run / f"refined_{a.initial}"
    out.mkdir(exist_ok=True)
    raw = dict(np.load(run / "initialization/wilor_raw.npz"))
    initial = dict(np.load(run / "initialization" / f"hands_{a.initial}.npz")) if a.initial != "raw" else raw
    obj = np.load(run / "objects/articulated_initial.npz")
    omap = {int(f): k for k, f in enumerate(obj["source_frame_idx"])}
    md = np.load(cfg["observation_masks"])
    masks = md["masks"]
    mmap = {int(f): k for k, f in enumerate(md["frame_indices"])}
    mano = load_mano()
    torch.set_num_threads(4)
    torch.manual_seed(7)
    raster = Rasterizer(height=270, width=480)
    tensor = lambda x: torch.tensor(x, dtype=torch.float32, device="cuda")
    K = tensor(raw["camera_K"])
    Ksmall = K.clone()
    Ksmall[:2] /= 2
    Ksmall[0, 2] -= .25
    Ksmall[1, 2] -= .25
    asset = Asset()
    result = dict(initial)
    output_v = initial["vertices_camera_m"].copy()
    output_j = initial["joints_camera_m"].copy()
    output_R = initial.get("mano_rotmat",np.concatenate([raw["global_orient"], raw["hand_pose"]], axis=2)).copy()
    output_b = initial["betas"].copy()
    identity = np.tile(np.eye(3),(len(raw["source_frame_idx"]),2,1,1))
    root_R = initial.get("external_root_R",initial.get("placement_R",identity)).copy()
    root_t = initial.get("external_root_t",np.einsum('thij,thj->thi',root_R,raw["translation"])+initial.get("placement_t",0)).copy()
    selected = np.ones((len(output_R),2),bool)
    if a.keyframes:
        keyframes = np.load(run/a.keyframes)
        np.testing.assert_array_equal(keyframes['source_frame_idx'],raw['source_frame_idx'])
        selected = keyframes['keyframe_mask']
        if selected.shape != (len(output_R),2) or selected.dtype != bool:
            raise ValueError('Invalid per-hand keyframe mask')
    trusted = a.initial in {"trusted","coarse"}
    logs = []
    # Anatomical finger groups in MANO's canonical joint order.
    groups = [[13, 14, 15], [1, 2, 3], [4, 5, 6], [10, 11, 12], [7, 8, 9]]
    weights = mano.lbs_weights.detach()
    finger_vertex = torch.stack([weights[:, g].sum(-1) for g in groups], -1)
    labels = finger_vertex.argmax(-1)
    # Palm is excluded from attraction but included in full-hand penetration.
    finger_strength = finger_vertex.max(-1).values
    for k, f in enumerate(raw["source_frame_idx"]):
        f = int(f)
        if not selected[k].any():
            logs.extend({'source_frame_idx':f,'hand':side,'selected_keyframe':False,'status':'not_selected_pending_interpolation'} for side in ['left','right'])
            continue
        oi = omap[f]
        sd = SceneSDF(asset, obj["object_joint_q_rad"][oi], obj["T_camera_base"][oi])
        whole = asset.whole(obj["object_joint_q_rad"][oi], obj["T_camera_base"][oi])
        with torch.no_grad():
            od = raster(tensor(whole.vertices), torch.tensor(whole.faces, device="cuda", dtype=torch.int32), Ksmall)["depth"][0]
        for h, side in enumerate(["left", "right"]):
            if not selected[k,h]:
                logs.append({'source_frame_idx':f,'hand':side,'selected_keyframe':False,'status':'not_selected_pending_interpolation'})
                continue
            R0 = tensor(output_R[k, h])[None]
            beta0 = tensor(output_b[k, h])[None]
            A0 = tensor(root_R[k,h])
            t0 = tensor(root_t[k,h])
            # Verify the exact checkpoint's MANO buffer convention before optimization.
            with torch.no_grad():
                vv, jj = run_mano(mano, R0, beta0, h, A0[None], t0[None])
                roundtrip = float((vv[0] - tensor(initial["vertices_camera_m"][k, h])).abs().max())
                if roundtrip > 1e-5:
                    raise ValueError(f"MANO raw roundtrip mismatch {f}/{side}: {roundtrip}")
            faces = torch.tensor(raw[f"faces_{side}"], dtype=torch.int32, device="cuda")
            face_label = labels[faces.long()].mode(dim=1).values
            area0 = tensor(trimesh.Trimesh(initial["vertices_camera_m"][k, h], raw[f"faces_{side}"], process=False).area_faces)
            pose = torch.nn.Parameter(torch.zeros((16, 3), device="cuda"))
            beta = torch.nn.Parameter(beta0.clone())
            rot = torch.nn.Parameter(torch.zeros(3, device="cuda"))
            translation = torch.nn.Parameter(torch.zeros(3, device="cuda"))
            mask = cv2.resize(masks[mmap[f], h].astype("uint8"), (480, 270), interpolation=cv2.INTER_NEAREST).astype(bool)
            objectmask = cv2.resize(masks[mmap[f], 2].astype("uint8"), (480, 270), interpolation=cv2.INTER_NEAREST).astype(bool)
            observed_order = tensor(mask.astype(float) - objectmask.astype(float))
            evidence = torch.tensor(mask | objectmask, device="cuda")
            support = mask | objectmask
            outside = cv2.distanceTransform((~support).astype("uint8"), cv2.DIST_L2, 5)
            outside_field = tensor(outside)[None, None]
            sample_xy = np.column_stack(np.nonzero(mask)[::-1])
            sample_xy = sample_xy[np.linspace(0, len(sample_xy) - 1, min(128, len(sample_xy))).astype(int)]
            sample_xy = tensor(sample_xy)
            root_mask = torch.ones((16, 1), device="cuda")
            root_mask[0] = 0
            def geometry():
                RR = batch_rodrigues((pose * root_mask).reshape(-1, 3)).reshape(1, 16, 3, 3) @ R0
                AA = batch_rodrigues(rot[None])[0] @ A0
                return (*run_mano(mano, RR, beta, h, AA[None], (t0 + translation)[None]), RR, AA)
            with torch.no_grad():
                v0, j0, _, _ = geometry()
                distances = sd(v0[0])
                near = float(distances.abs().min())
                gate = near < .010
                uv0h = v0[0] @ K.T
                uv0 = uv0h[:, :2] / uv0h[:, 2:3]
            def pixel_trust(v):
                ph = v[0] @ K.T
                uv = ph[:, :2] / ph[:, 2:3].clamp_min(.01)
                return ((uv - uv0) / 5).square().mean()
            log = {"source_frame_idx": f, "hand": side, "initial_surface_gap_m": near,
                   "paper_10mm_gate": gate, "mano_roundtrip_max_m": roundtrip, "cycles": [],"selected_keyframe":True}
            if not gate:
                logs.append(log)
                root_R[k, h], root_t[k, h] = A0.cpu().numpy(), t0.cpu().numpy()
                print("Refine gate skipped", f, side, near, flush=True)
                continue
            # Palm-side selector: topology-stable canonical anatomical normal.
            with torch.no_grad():
                center = v0[0][faces.long()].mean(1)
                normals = torch.linalg.cross(v0[0][faces.long()][:, 1] - v0[0][faces.long()][:, 0],
                                              v0[0][faces.long()][:, 2] - v0[0][faces.long()][:, 0])
                palmnormal = torch.linalg.cross(j0[0, 17] - j0[0, 0], j0[0, 5] - j0[0, 0])
                if h == 0:
                    palmnormal = -palmnormal
                palmar = (normals @ palmnormal) > 0
                ell = float((j0[0, 8] - j0[0, 7]).norm())
            for cycle in range(cfg["refinement"]["cycles"]):
                image_opt = torch.optim.Adam([{"params": [pose], "lr": .002}, {"params": [beta], "lr": .02}])
                image_value = 0.
                for step in range(cfg["refinement"]["steps_per_stage"]):
                    v, j, _, _ = geometry()
                    r = raster(v, faces, Ksmall, attributes=F.one_hot(labels, 5).float(), antialias=True)
                    overlap = (od > 0) & (r["face_id"][0] >= 0) & evidence
                    order = pose.sum() * 0
                    for finger in range(5):
                        w = (r["silhouette"][0] * r["attributes"][0, :, :, finger] * overlap).detach()
                        order = order + (w * torch.sigmoid(observed_order * (r["depth"][0] - od) / .005)).sum() / w.sum().clamp_min(1)
                    uvh = v[0] @ Ksmall.T
                    uv = uvh[:, :2] / uvh[:, 2:3].clamp_min(.01)
                    grid = 2 * (uv + .5) / tensor([480, 270]) - 1
                    support_loss = F.grid_sample(outside_field, grid[None, None], align_corners=False, padding_mode="border").square().mean() / 25
                    coverage = torch.cdist(sample_xy, uv).min(-1).values.square().mean() / 25
                    prior = (pose / .3).square().mean() + .1 * (beta - beta0).square().mean()
                    loss = 30 * order / 5 + 2 * support_loss + .2 * coverage + prior
                    if trusted:
                        loss = loss + 5 * pixel_trust(v)
                    image_opt.zero_grad()
                    loss.backward()
                    image_opt.step()
                    with torch.no_grad():
                        pose.clamp_(-.45, .45)
                        beta.copy_(torch.maximum(torch.minimum(beta, beta0 + 1), beta0 - 1))
                    image_value = float(loss.detach())
                contact_opt = torch.optim.Adam([pose, rot, translation], lr=.001)
                contact_value = 0.
                enclosure = []
                if a.contact_model == 'paper_proxy':
                    with torch.no_grad():
                        ev,_,_,_ = geometry()
                    for finger in range(5):
                        enclosure.append(enclosure_area_proxy(ev[0][(labels==finger)&(finger_strength>.5)].cpu().numpy(),
                            whole.triangles_center,whole.area_faces,ell))
                for step in range(cfg["refinement"]["steps_per_stage"]):
                    v, j, _, _ = geometry()
                    centers = v[0][faces.long()].mean(1)
                    phi = sd(centers)
                    attraction = pose.sum() * 0
                    for finger in range(5):
                        use = (face_label == finger) & palmar
                        # Attraction only on initially near fingers: do not invent all-finger grasps.
                        with torch.no_grad():
                            active = bool((sd(v0[0][(labels == finger) & (finger_strength > .5)]).abs() < .010).any())
                        if active:
                            w = area0 * use
                            d = phi.relu()
                            sigma = .5 * ell
                            energy = attraction_energy(d,sigma) if a.contact_model=='paper_proxy' else sigma*torch.log1p(d/sigma)
                            attraction = attraction + (w * energy).sum() / w.sum().clamp_min(1e-9)
                    pe = (F.relu(-phi - .001 * ell) / (.5 * ell)).square()
                    if a.contact_model == 'paper_proxy':
                        penetration = pose.sum()*0
                        for finger in range(5):
                            w = area0*(face_label==finger)
                            penetration = penetration + enclosure[finger]['multiplier']*(w*pe).sum()/w.sum().clamp_min(1e-9)/5
                        # Additional full-surface palm penalty; preserve pilot's conservative guard.
                        palm_weight = area0*(~(finger_strength[faces.long()].mean(-1)>.5))
                        penetration = penetration + (palm_weight*pe).sum()/area0.sum()
                    else:
                        penetration = (pe * area0).sum() / area0.sum()
                    # Legacy alone keeps multiplier=1; paper_proxy uses the
                    # documented, detached convex-envelope area approximation.
                    loss = 66 * attraction / 5 + 700000 * penetration + 2 * (pose / .3).square().mean() + (translation / .015).square().mean() + (rot / .15).square().mean()
                    if trusted:
                        loss = loss + 15 * pixel_trust(v)
                    contact_opt.zero_grad()
                    loss.backward()
                    contact_opt.step()
                    with torch.no_grad():
                        pose.clamp_(-.45, .45)
                        rot.clamp_(-.12, .12)
                        translation.clamp_(-.015, .015)
                    contact_value = float(loss.detach())
                with torch.no_grad():
                    vv, jj, _, _ = geometry()
                    displacement = (vv - v0).norm(dim=-1).mean()
                current_crossings = crossing_state(whole, jj[0].cpu().numpy())
                active_parameters = list(range(45, 51))
                for item in current_crossings:
                    for joint in groups[item["finger"]]:
                        active_parameters.extend(range(3*(joint-1), 3*joint))
                parameters = np.r_[pose.detach().cpu().numpy()[1:].ravel(), rot.detach().cpu().numpy(), translation.detach().cpu().numpy()]
                def repair_geometry(p):
                    with torch.no_grad():
                        pb = tensor(p)
                        batchpose = torch.cat([torch.zeros((len(p), 1, 3), device="cuda"), pb[:, :45].reshape(-1, 15, 3)], 1)
                        RR = batch_rodrigues(batchpose.reshape(-1, 3)).reshape(-1, 16, 3, 3) @ R0
                        AA = batch_rodrigues(pb[:, 45:48]) @ A0
                        rv, rj = run_mano(mano, RR, beta.detach().expand(len(p), -1), h, AA, t0 + pb[:, 48:51])
                        return rv.cpu().numpy(), rj.cpu().numpy()
                def repair_distance(v):
                    with torch.no_grad():
                        return sd(tensor(v)).cpu().numpy()
                repaired, repair_log = repair_crossings(parameters, repair_geometry, whole, raw["camera_K"],
                    active_parameters=sorted(set(active_parameters)), eps=np.r_[np.full(48, 1e-4), np.full(3, 1e-5)],
                    reference_vertices=v0[0].detach().cpu().numpy(), signed_distance=repair_distance,
                    finger_vertex_indices=[torch.nonzero(labels == fidx).flatten().cpu().numpy() for fidx in range(5)])
                with torch.no_grad():
                    pose[1:].copy_(tensor(repaired[:45]).reshape(15, 3))
                    rot.copy_(tensor(repaired[45:48]))
                    translation.copy_(tensor(repaired[48:51]))
                log["cycles"].append({"cycle": cycle, "image_loss": image_value, "contact_loss": contact_value,
                                       "mean_vertex_displacement_m": float(displacement),
                                        "crossing_repair": repair_log,"enclosure_per_finger":enclosure})
            with torch.no_grad():
                vv, jj, RR, AA = geometry()
                if trusted:
                    ph = vv[0] @ K.T
                    drift = ((ph[:, :2] / ph[:, 2:3]) - uv0).norm(dim=-1)
                    log["final_pixel_motion_p50_p95"] = torch.quantile(drift, tensor([.5, .95])).cpu().tolist()
                    log["image_trust_rollback"] = bool(drift.median() > 10 or torch.quantile(drift, .95) > 20)
                    if log["image_trust_rollback"]:
                        vv, jj, RR, AA = v0, j0, R0, A0
                        beta.copy_(beta0)
                        translation.zero_()
                output_v[k, h], output_j[k, h] = vv[0].cpu(), jj[0].cpu()
                output_R[k, h], output_b[k, h] = RR[0].cpu(), beta[0].cpu()
                root_R[k, h], root_t[k, h] = AA.cpu(), (t0 + translation).cpu()
            logs.append(log)
            save_json(out / "optimization_log.json", logs)
            print("Refined", f, side, flush=True)
    result.update(vertices_camera_m=output_v, joints_camera_m=output_j, mano_rotmat=output_R,
                  betas=output_b, external_root_R=root_R, external_root_t=root_t)
    np.savez_compressed(out / "hands.npz", **result)
    save_json(out / "optimization_log.json", logs)
    save_json(out / "method.json", {"status": "partial algorithm pilot, not full OmniHOI reproduction",
        "implemented": ["per-finger stop-gradient occlusion-order loss", "palmar attraction with near-finger gate", "full surface area-weighted penetration", "alternating theta/beta then theta/root", "Algorithm-1-style numerical crossing repair: odd/even crossings, all-vertex pixel metric, damped finite differences, line search and rollback"],
        "not_implemented": (["paper enclosed-area multiplier"] if a.contact_model=='legacy' else ["author-exact enclosure geometry/normalization"]),
        "contact_model":a.contact_model,
        "attraction_formula":"(d/sigma)*log1p(d/sigma)" if a.contact_model=='paper_proxy' else "legacy sigma*log1p(d/sigma)",
        "enclosure_proxy":"finger convex hull object face-center area/ell^2, exponent capped at 8, refreshed/detached each cycle" if a.contact_model=='paper_proxy' else None,
        "selected_keyframes_per_hand":selected.sum(0).tolist(),
        "joint_temporal_optimization":False,
        "source_frame_count": len(raw["source_frame_idx"]),
        "contiguous_source_frames": bool(np.all(np.diff(raw["source_frame_idx"]) == 1)),
        "temporal_smoothing_applied": False,
        "extensions": ["pose/beta/placement trust bounds", "mask support/coverage priors", "half-resolution image-stage rasterization", "palmar selector from anatomical joint normal requires visual review", "trusted variant adds projection priors in both stages and final rollback above 10px median/20px P95"],
        "initial_variant": a.initial,
        "not_a_final_result": True})


if __name__ == "__main__":
    main()

"""Algorithm-1-style damped minimum-pixel-motion crossing repair.

The intersected triangle/segment is frozen only for linearization. Every trial
is checked again against actual triangles (including nonzero even parity).
Failure, new crossings, or excessive displacement rolls the entire repair back.
Finite differences avoid depending on a differentiable discrete ray caster.
"""
import numpy as np
from .geometry import project


def crossing_state(mesh, joints):
    state = []
    for finger in range(5):
        chain = joints[[0] + list(range(1 + 4*finger, 5 + 4*finger))]
        intersections = []
        arc = 0.
        for k, (a, b) in enumerate(zip(chain[:-1], chain[1:])):
            length = np.linalg.norm(b-a)
            if length < 1e-9:
                continue
            direction = (b-a) / length
            locations, _, faces = mesh.ray.intersects_location(a[None], direction[None], multiple_hits=True)
            d = (locations-a) @ direction
            for row in np.flatnonzero((d > 1e-7) & (d < length-1e-7)):
                intersections.append((arc+d[row], k, int(faces[row]), locations[row]))
            arc += length
        intersections.sort(key=lambda x: x[0])
        unique = []
        for hit in intersections:
            if not unique or hit[0] - unique[-1][0] > 1e-5:
                unique.append(hit)
        if unique:
            distance, segment, face, point = unique[0]
            state.append({"finger": finger, "count": len(unique), "segment": segment,
                          "face_point": np.array(point), "normal": mesh.face_normals[face],
                          "rho": arc-distance})
    return state


def linearized_residual(joints_batch, state, clearance):
    values = []
    for item in state:
        f, k = item["finger"], item["segment"]
        chain = joints_batch[:, [0] + list(range(1+4*f, 5+4*f))]
        a, b = chain[:, k], chain[:, k+1]
        denominator = (b-a) @ item["normal"]
        denominator = np.where(np.abs(denominator) < 1e-9, np.copysign(1e-9, denominator+1e-15), denominator)
        t = ((item["face_point"]-a) @ item["normal"]) / denominator
        lengths = np.linalg.norm(np.diff(chain, axis=1), axis=-1)
        values.append((1-t) * lengths[:, k] + lengths[:, k+1:].sum(-1) + clearance)
    return np.stack(values, -1)


def repair_crossings(parameters, geometry, mesh, K, active_parameters=None,
                     eps=None, reference_vertices=None, clearance=.002,
                     cycle_limit=.005, total_limit=.015, iterations=8,
                     signed_distance=None, finger_vertex_indices=None):
    """geometry accepts batched parameter rows and returns numpy (vertices,joints).

    Returns (parameters, audit). Both 1/3/... and 2/4/... intersection counts
    trigger repair. All MANO vertices define the pixel-motion metric.
    """
    p0 = np.array(parameters, float)
    v0, j0 = geometry(p0[None])
    state = crossing_state(mesh, j0[0])
    log = {"initial_counts": {str(r["finger"]): r["count"] for r in state},
           "accepted_steps": [], "status": "no_crossing"}
    if not state:
        return p0, log
    initial_fingers = {r["finger"] for r in state}
    def current_state(v, j):
        items = crossing_state(mesh, j)
        crossing_fingers = {r["finger"] for r in items}
        if signed_distance is not None and finger_vertex_indices is not None:
            phi = signed_distance(v[None])[0]
            for f in initial_fingers - crossing_fingers:
                indices = finger_vertex_indices[f]
                vi = indices[np.argmin(phi[indices])]
                if phi[vi] < -1e-6:
                    items.append({"finger": f, "count": 0, "vertex": vi, "rho": float(-phi[vi])})
        return items
    def residuals(vb, jb, items):
        columns = []
        for item in items:
            if "vertex" in item:
                phi = signed_distance(vb[:, item["vertex"]:item["vertex"]+1])
                columns.append(-phi[:, 0] + clearance)
            else:
                columns.append(linearized_residual(jb, [item], clearance)[:, 0])
        return np.stack(columns, -1)
    p = p0.copy()
    reference_vertices = v0[0] if reference_vertices is None else reference_vertices
    active = np.arange(len(p)) if active_parameters is None else np.array(active_parameters, int)
    epsilon = np.full(len(p), 1e-4) if eps is None else np.array(eps, float)
    for iteration in range(iterations):
        v, j = geometry(p[None])
        state = current_state(v[0], j[0])
        if not state:
            log.update(status="repaired", mean_vertex_displacement_m=float(np.linalg.norm(v[0]-v0[0], axis=-1).mean()))
            return p, log
        offsets = np.zeros((len(active), len(p)))
        offsets[np.arange(len(active)), active] = epsilon[active]
        batch = np.vstack([p+offsets, p-offsets])
        vb, jb = geometry(batch)
        uv = project(vb, K).reshape(len(batch), -1)
        Juv = ((uv[:len(active)] - uv[len(active):]) / (2*epsilon[active, None])).T
        residual = residuals(v, j, state)[0]
        rb = residuals(vb, jb, state)
        Jr = ((rb[:len(active)] - rb[len(active):]) / (2*epsilon[active, None])).T
        M = Juv.T @ Juv / Juv.shape[0]
        # Relative diagonal damping preserves radian/metre parameter scaling.
        M += np.diag(np.maximum(np.diag(M), 1e-6) * 1e-3)
        try:
            X = np.linalg.solve(M, Jr.T)
            normal = Jr @ X
            update = X @ np.linalg.solve(normal + np.eye(len(residual))*1e-7, -residual)
        except np.linalg.LinAlgError:
            log["status"] = "singular_rollback"
            return p0, log
        accepted = False
        oldrho = sum(r["rho"] for r in state)
        for alpha in [1., .5, .25, .125, .0625, .03125, .015625]:
            trial = p.copy()
            trial[active] += alpha * update
            vt, jt = geometry(trial[None])
            cycle_displacement = np.linalg.norm(vt[0]-v0[0], axis=-1).mean()
            total_displacement = np.linalg.norm(vt[0]-reference_vertices, axis=-1).mean()
            if cycle_displacement > cycle_limit or total_displacement > total_limit:
                continue
            newstate = current_state(vt[0], jt[0])
            newrho = sum(r["rho"] for r in newstate)
            # Reject newly crossing fingers and require a true residual decrease.
            if not {r["finger"] for r in newstate}.issubset({r["finger"] for r in state}):
                continue
            if newrho < oldrho - 1e-7:
                p = trial
                log["accepted_steps"].append({"iteration": iteration, "alpha": alpha,
                    "rho_before_after_m": [oldrho, newrho], "mean_vertex_displacement_m": float(cycle_displacement)})
                accepted = True
                break
        if not accepted:
            log["status"] = "line_search_failed_rollback"
            return p0, log
    final_v, final_j = geometry(p[None])
    if current_state(final_v[0], final_j[0]):
        log["status"] = "iteration_limit_rollback"
        return p0, log
    log["status"] = "repaired"
    return p, log

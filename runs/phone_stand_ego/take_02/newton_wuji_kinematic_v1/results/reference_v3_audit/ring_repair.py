"""Speed-constrained local corrections on the recorded native collision geometry."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize


def fit_ring(geometry, active_frames, before):
    frames, original, fps = geometry.frames, geometry.source, 30.
    selected = active_frames[before < .5]
    edited = original.copy()
    ring = geometry.ring_ids
    active_rows = np.searchsorted(frames, active_frames)
    full_cap = np.abs(np.diff(original[:, ring], axis=0)).max(0)
    active_cap = np.abs(np.diff(original[active_rows][:, ring], axis=0)).max(0)
    targets = set(selected.tolist())
    pad = 7
    groups = np.split(selected, np.flatnonzero(np.diff(selected) > 2 * pad) + 1) if selected.size else []
    audits = []
    for group in groups:
        first, last = int(group[0] - pad), int(group[-1] + pad)
        indices = np.flatnonzero((frames >= first) & (frames <= last))
        reference = original[indices][:, ring]
        templates = geometry.cpu_templates(indices)
        tested = np.flatnonzero(np.isin(frames[indices], active_frames))
        pairs = geometry.ring_hook_pairs
        n = len(indices)
        stitch = np.zeros((n + 2, n))
        stitch[1:-1] = np.eye(n)
        orig_step = np.diff(original[indices[0] - 1:indices[-1] + 2, ring], axis=0)
        row_frames = frames[indices[0]:indices[-1] + 2]
        limits = np.where(((row_frames > active_frames[0]) & (row_frames <= active_frames[-1]))[:, None],
                          active_cap, full_cap)
        speed = LinearConstraint(np.kron(np.diff(stitch, axis=0), np.eye(4)),
                                 (-limits - orig_step).ravel(), (limits - orig_step).ravel())
        bounds = Bounds((geometry.ring_limits[:, 0] - reference).ravel(),
                        (geometry.ring_limits[:, 1] - reference).ravel())
        bends = np.diff(stitch, n=2, axis=0)
        cost = np.kron(np.eye(n) + 12. * bends.T @ bends, np.eye(4))
        cache = {}

        def distance(x):
            if "x" not in cache or not np.array_equal(x, cache["x"]):
                angles = reference + x.reshape(n, 4)
                cache.update(x=x.copy(), angles=angles,
                             distances=np.array([geometry.ring_distances(templates[i], angles[i], pairs)
                                                 for i in tested]))
            return cache["distances"]

        def jac(x):
            distance(x)
            angles = cache["angles"]
            delta = 2e-5
            result = np.zeros((len(tested), len(pairs), n, 4))
            for row, i in enumerate(tested):
                result[row, :, i, :] = np.array([
                    (geometry.ring_distances(templates[i], angles[i] + dv, pairs)
                     - geometry.ring_distances(templates[i], angles[i] - dv, pairs)) / (2 * delta)
                    for dv in delta * np.eye(4)]).T
            return result.reshape(-1, n * 4)

        threshold = np.array([.505 if int(frames[indices[i]]) in targets else .025 for i in tested])[:, None]
        profile = np.sin(np.linspace(0, np.pi, n))[:, None]
        starts = ((0., 0., 0., 0.), (5., -6., 8., 0.), (-8., 7., -5., 0.),
                  (10., 9., 5., 2.), (-10., -9., -5., -2.))
        attempts = []
        for seed in starts:
            initial = (profile * np.deg2rad(seed)).ravel()
            fit = minimize(lambda x: .5 * x @ cost @ x, initial, jac=lambda x: cost @ x,
                           bounds=bounds, method="SLSQP",
                           constraints=[speed, {"type": "ineq", "fun": lambda x: (distance(x) - threshold).ravel(),
                                                "jac": jac}], options={"maxiter": 105, "ftol": 1e-10})
            margin = float((distance(fit.x) - threshold).min())
            steps = speed.A @ fit.x
            feasible = margin >= -1e-4 and (steps >= speed.lb - 2e-8).all() and (steps <= speed.ub + 2e-8).all()
            attempts.append({"initializer_deg": seed, "solver_success": bool(fit.success), "feasible": bool(feasible),
                             "iterations": int(fit.nit), "min_margin_to_target_mm": margin})
            if feasible:
                break
        else:
            raise RuntimeError(f"No feasible ring correction for frames {first}–{last}: {attempts}")
        edited[np.ix_(indices, ring)] = reference + fit.x.reshape(n, 4)
        audits.append({"support_frames": [first, last], "margin_target_frames": group.tolist(), "attempts": attempts,
                       "max_abs_change_deg": float(np.rad2deg(abs(fit.x).max()))})
        print("ring block", audits[-1], flush=True)
    return edited, audits, active_cap * fps, full_cap * fps

"""Paper-guided adaptive source-time keyframes; no matrix/vertex interpolation."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp
from .sequence import validate_timebase


def smooth_rotations(matrices, sigma=1.25):
    matrices = np.asarray(matrices)
    shape = matrices.shape
    result = np.empty(shape)
    flat = matrices.reshape(len(matrices), -1, 3, 3)
    for j in range(flat.shape[1]):
        q = Rotation.from_matrix(flat[:, j]).as_quat()
        for t in range(1, len(q)):
            if q[t] @ q[t-1] < 0:
                q[t] *= -1
        q = gaussian_filter1d(q, sigma=sigma, axis=0, mode='nearest')
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        result.reshape(len(matrices), -1, 3, 3)[:, j] = Rotation.from_quat(q).as_matrix()
    return result


def smooth_values(values, sigma=1.25):
    # Median removes isolated detector impulses; Gaussian is a documented
    # implementation choice (the paper does not specify its smoothing kernel).
    size = (3,) + (1,) * (np.ndim(values)-1)
    return gaussian_filter1d(median_filter(values, size=size, mode='nearest'),
                             sigma=sigma, axis=0, mode='nearest')


def adaptive_keyframes(translation, wrist_rotation, pose_rotation, ids, times,
                       ratio=.2, length_unit=.02):
    validate_timebase(ids, times)
    n = len(ids)
    if not 0 < ratio <= 1 or length_unit <= 0:
        raise ValueError('Invalid sampling ratio or length unit')
    count = min(n, max(2, int(round(ratio*n))))
    # Eq. (1) second-order wrist translation, wrist matrix Frobenius change,
    # and unwrapped finger axis-angle changes. Units/relative weights are
    # explicit choices because the paper gives no numerical omega values.
    dt2 = np.diff(translation, n=2, axis=0)
    dr2 = np.diff(wrist_rotation, n=2, axis=0)
    p = pose_rotation.reshape(n, -1, 3, 3)
    angles = np.stack([Rotation.from_matrix(p[:, j]).as_rotvec() for j in range(p.shape[1])], axis=1)
    angles = np.unwrap(angles, axis=0)
    da2 = np.diff(angles, n=2, axis=0)
    signal = np.zeros(n)
    # Eq. (1) uses norms, not squared norms, *inside* the outer square root.
    # omega_trans=1/length_unit, omega_rot=1, omega_joint=1/njoints.
    signal[1:-1] = np.sqrt(np.linalg.norm(dt2, axis=-1)/length_unit +
                           np.linalg.norm(dr2, axis=(-2,-1)) +
                           np.mean(np.linalg.norm(da2, axis=-1), axis=-1))
    cumulative = np.cumsum(signal)
    if cumulative[-1] < 1e-12:
        indices = np.round(np.linspace(0, n-1, count)).astype(int)
    else:
        targets = np.linspace(0, cumulative[-1], count)
        selected = {0, n-1}
        # Select nearest *unused* source frame for each target, preventing
        # repeated indices when a large transient crosses several thresholds.
        for target in targets[1:-1]:
            order = np.argsort(np.abs(cumulative-target), kind='stable')
            selected.add(next(int(i) for i in order if int(i) not in selected))
        indices = np.array(sorted(selected))
    mask = np.zeros(n, bool)
    mask[indices] = True
    assert mask.sum() == count and mask[0] and mask[-1]
    return mask, signal, cumulative


def interpolate_rotations(key_times, matrices, times):
    matrices = np.asarray(matrices)
    out = np.empty((len(times),) + matrices.shape[1:])
    flat = matrices.reshape(len(key_times), -1, 3, 3)
    for j in range(flat.shape[1]):
        out.reshape(len(times), -1, 3, 3)[:, j] = Slerp(key_times, Rotation.from_matrix(flat[:, j]))(times).as_matrix()
    return out


def interpolate_values(key_times, values, times):
    return PchipInterpolator(key_times, values, axis=0, extrapolate=False)(times)

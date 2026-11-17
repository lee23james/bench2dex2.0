"""Equation (3) losses and explicitly approximate enclosure-area estimator."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError
import torch


def attraction_energy(distance, sigma):
    d = torch.relu(distance) / sigma
    return d * torch.log1p(d)


def enclosure_area_proxy(finger_vertices, object_points, object_area, length_unit,
                         max_exponent=8.):
    """Object area inside a closed convex envelope of a curved finger.

    A curled finger's skin is not itself a closed volume around an object.
    The paper does not define a closure or area normalization. We explicitly
    close each finger by its convex hull and normalize m² by distal length².
    The discrete estimate is refreshed once per alternating cycle, detached
    from gradients, and its exponent is capped for numerical safety.
    This is NOT claimed to match an unpublished author implementation.
    """
    v, p, area = map(np.asarray, [finger_vertices, object_points, object_area])
    if length_unit <= 0 or not np.isfinite(v).all():
        raise ValueError('Invalid enclosure geometry')
    try:
        hull = ConvexHull(v)
    except QhullError:
        return {'area_m2': 0., 'normalized_area': 0., 'exponent': 0., 'multiplier': 1., 'degenerate_hull': True}
    inside = np.ones(len(p), bool)
    for equation in hull.equations:
        inside &= p @ equation[:3] + equation[3] <= 1e-8
    enclosed = float(area[inside].sum())
    normalized = enclosed / length_unit**2
    exponent = min(normalized, max_exponent)
    return {'area_m2': enclosed, 'normalized_area': normalized,
            'exponent': exponent, 'multiplier': float(np.exp(exponent)),
            'exponent_capped': bool(normalized > max_exponent), 'degenerate_hull': False}

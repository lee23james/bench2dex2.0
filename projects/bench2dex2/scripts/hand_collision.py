"""Differentiable sampled-surface collision utilities; positive-inside SDFs.

Sampling is incomplete: it cannot certify triangle intersections, hand volume,
self-collision, or geometry missing from an SDF. Units are metres.
"""
from pathlib import Path
import pickle
import numpy as np
import torch
import torch.nn.functional as F


def load_faces(path=None, sources=(), vertex_count=778):
    candidates = []
    if path is not None:
        path = Path(path)
        if path.suffix.lower() in ('.pkl', '.pickle'):
            with path.open('rb') as stream:
                candidates.append(pickle.load(stream, encoding='latin1'))
        elif path.suffix.lower() == '.npy':
            candidates.append(np.load(path, allow_pickle=False))
        else:
            with np.load(path, allow_pickle=False) as archive:
                candidates.append(dict(archive))
    else:
        candidates.extend(sources)
    for source in candidates:
        if isinstance(source, (np.ndarray, torch.Tensor)):
            values = [source]
        elif isinstance(source, dict):
            values = [v for k, v in source.items()
                      if k.split('.')[-1] in ('faces', 'faces_tensor', 'th_faces', 'f')]
        else:
            values = [getattr(source, k, None) for k in ('faces', 'faces_tensor', 'th_faces')]
        for value in values:
            if value is None:
                continue
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            value = np.asarray(value)
            if value.ndim != 2 or value.shape[1] != 3 or not len(value):
                continue
            if not np.issubdtype(value.dtype, np.integer):
                continue
            if value.min() < 0 or value.max() >= vertex_count:
                raise ValueError('Hand face indices outside vertex range')
            return torch.as_tensor(value.astype(np.int64))
    raise ValueError('MANO topology unavailable: pass --hand-faces MANO_RIGHT.pkl or faces.npy/npz')


def mesh_edges(faces):
    edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    return torch.unique(edges.sort(dim=-1).values, dim=0)


def surface_samples(vertices, faces, edges=None):
    """Vertices, face centroids and unique edge midpoints, preserving gradients."""
    if edges is None:
        edges = mesh_edges(faces)
    return torch.cat((vertices, vertices[..., faces, :].mean(-2),
                      vertices[..., edges, :].mean(-2)), dim=-2)


def sample_sdf(points_local, field, lo, hi):
    """Trilinear sampling of a [Z,Y,X] field, with XYZ bounds.

    Outside the padded grid, extend boundary distance downwards by distance to
    the grid box. This avoids treating a positive border as an infinite solid.
    A padded field with exterior boundaries is still required.
    """
    grid = (points_local - lo) / (hi - lo) * 2 - 1
    values = F.grid_sample(field.reshape(1, 1, *field.shape[-3:]),
                           grid.reshape(1, 1, -1, 1, 3), mode='bilinear',
                           padding_mode='border', align_corners=True)
    outside = (points_local - points_local.clamp(min=lo, max=hi)).norm(dim=-1)
    return values.reshape(points_local.shape[:-1]) - outside


def collision_terms(signed, margin_m=0.0005, scale_m=0.003):
    """Equal-weight mean and worst squared depth per frame/hand.

    Positive margin requests clearance outside the estimated object surface.
    The maximum term prevents dilution by many nonpenetrating samples.
    """
    if margin_m < 0 or scale_m <= 0:
        raise ValueError('Nonnegative margin and positive scale required')
    depth = torch.relu(signed + margin_m)
    squared = (depth / scale_m).square()
    mean = squared.mean()
    worst = squared.amax(dim=-1).mean()
    return mean + worst, mean, worst, depth

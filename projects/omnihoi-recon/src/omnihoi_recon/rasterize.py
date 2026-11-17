"""Differentiable OpenCV camera rasterization with explicit image row convention.

Backend adaptation: nvdiffrast instead of the paper's PyTorch3D. Outputs use
top-left image origin and perspective-correct barycentric interpolation.
"""
import torch
import nvdiffrast.torch as dr


def clip_vertices(vertices, K, height, width, near=.01, far=10.):
    if vertices.ndim == 2:
        vertices = vertices[None]
    X, Y, Z = vertices.unbind(-1)
    x = 2 * (K[0, 0] * X + (K[0, 2] + .5) * Z) / width - Z
    y = Z - 2 * (K[1, 1] * Y + (K[1, 2] + .5) * Z) / height
    z = (far + near) / (far - near) * Z - 2 * far * near / (far - near)
    return torch.stack([x, y, z, Z], -1).contiguous()


class Rasterizer:
    def __init__(self, height=540, width=960):
        self.height, self.width = height, width
        self.context = dr.RasterizeCudaContext()

    def __call__(self, vertices, faces, K, attributes=None, antialias=False):
        v = vertices[None] if vertices.ndim == 2 else vertices
        faces = faces.to(device=v.device, dtype=torch.int32).contiguous()
        clip = clip_vertices(v, K, self.height, self.width)
        rast, _ = dr.rasterize(self.context, clip, faces, resolution=[self.height, self.width])
        xyz, _ = dr.interpolate(v.contiguous(), rast, faces)
        silhouette = (rast[..., 3:] > 0).to(v.dtype)
        if antialias:
            silhouette = dr.antialias(silhouette, rast, clip, faces)
        output = {"points": xyz.flip(1), "depth": xyz[..., 2].flip(1),
                  "silhouette": silhouette[..., 0].flip(1), "face_id": rast[..., 3].long().flip(1) - 1,
                  "barycentric": torch.cat([rast[..., :2], 1 - rast[..., :2].sum(-1, keepdim=True)], -1).flip(1)}
        if attributes is not None:
            if attributes.ndim == 2:
                attributes = attributes[None]
            attr, _ = dr.interpolate(attributes.contiguous(), rast, faces)
            output["attributes"] = attr.flip(1)
        return output

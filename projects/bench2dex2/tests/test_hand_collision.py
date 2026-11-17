"""Synthetic coverage/gradient tests; no MANO assets or CUDA required."""
import sys
import unittest
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from hand_collision import mesh_edges, surface_samples, sample_sdf, collision_terms


class CollisionTests(unittest.TestCase):
    def slab(self, nz):
        lo = torch.tensor([-.01, -.01, -.004])
        hi = -lo
        z, y, x = torch.meshgrid(torch.linspace(lo[2], hi[2], nz),
            torch.linspace(lo[1], hi[1], 3), torch.linspace(lo[0], hi[0], 3), indexing='ij')
        # Exact positive-inside distance to a closed box, 0.8 mm thick.
        q = torch.stack((x.abs()-.01, y.abs()-.01, z.abs()-.0004), -1)
        sdf = -(q.clamp_min(0).norm(dim=-1)+q.amax(-1).clamp_max(0))
        return sdf, lo, hi

    def test_edges_and_centroid_find_vertex_missed_slab(self):
        faces = torch.tensor([[0, 1, 2]])
        field, lo, hi = self.slab(33)
        # First triangle crosses at edge midpoints; second at its centroid.
        for zs, sample_index in (([-.003, .003, .003], 4), ([-.003, .0015, .0015], 3)):
            v = torch.tensor([[[-.002, -.002, zs[0]], [.002, -.002, zs[1]], [0., .002, zs[2]]]], requires_grad=True)
            points = surface_samples(v, faces)
            self.assertEqual(points.shape, (1, 7, 3))
            vertex_loss = collision_terms(sample_sdf(v, field, lo, hi), 0)[0]
            signed = sample_sdf(points, field, lo, hi)
            loss = collision_terms(signed, 0)[0]
            self.assertEqual(float(vertex_loss), 0.)
            self.assertGreater(float(signed[0, sample_index]), 0.)
            self.assertGreater(float(loss), 0.)
            loss.backward()
            self.assertTrue(torch.isfinite(v.grad).all())
        # Adjacent faces must not duplicate their shared edge.
        self.assertEqual(len(mesh_edges(torch.tensor([[0, 1, 2], [2, 1, 3]]))), 5)

    def test_margin_provides_outside_gradient(self):
        field, lo, hi = self.slab(33)
        point = torch.tensor([[[0., 0., .0006]]], requires_grad=True)
        signed = sample_sdf(point, field, lo, hi)
        self.assertEqual(float(collision_terms(signed, 0)[0]), 0.)
        loss = collision_terms(signed, .0005)[0]
        self.assertGreater(float(loss), 0.)
        loss.backward()
        self.assertLess(float(point.grad[0, 0, 2]), 0.)

    def test_worst_term_is_not_diluted(self):
        signed = torch.full((2, 1000), -.01)
        signed[0, 0] = .003
        total, mean, worst, _ = collision_terms(signed, 0)
        self.assertAlmostEqual(float(mean), .0005, places=6)
        self.assertAlmostEqual(float(worst), .5, places=6)
        self.assertAlmostEqual(float(total), .5005, places=6)

    def test_sampling_cannot_recover_unresolved_slab(self):
        field, lo, hi = self.slab(4)  # No positive grid nodes inside thin slab.
        point = torch.zeros((1, 1, 3))
        self.assertEqual(float(collision_terms(sample_sdf(point, field, lo, hi), 0)[0]), 0.)
        fine, lo, hi = self.slab(33)
        self.assertGreater(float(collision_terms(sample_sdf(point, fine, lo, hi), 0)[0]), 0.)


if __name__ == '__main__':
    unittest.main()

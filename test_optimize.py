import unittest
import numpy as np
import torch
from model import Model, early_weights, football, raster
from optimize import folds, combine


class Experiments(unittest.TestCase):
    def test_windows(self):
        t = torch.tensor([14, 15, 25, 26, 35, 36, 45, 46])
        self.assertEqual(early_weights(t).tolist(), [0, 2, 2, 1.5, 1.5, 1, 1, 0.5])

    def test_roles(self):
        a = torch.zeros(1, 23, 7)
        r = torch.tensor(
            [[0, 1, 2, 2, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 7, 7, 7, 8, 8]]
        )
        self.assertAlmostEqual(raster(a, r, roles=True)[0, 5].sum().item(), 2, places=4)
        a[:, 11:22, 0] = 4
        a[:, 2:4, 0] = 3
        f = football(a[:, None], r)
        self.assertAlmostEqual(f[0, 0, 2].item(), 0.4)
        self.assertAlmostEqual(f[0, 0, 10].item(), 0.5)

    def test_prefix(self):
        torch.manual_seed(17)
        a = torch.randn(2, 28, 23, 7)
        r = torch.arange(22)[None].repeat(2, 1) % 9
        m = torch.ones(2, 28, dtype=torch.bool)
        m[0, :4] = False
        c = torch.randn(2, 16)
        net = Model(
            16, width=64, roles=True, attention=True, graph=True, geometry=True, depth=3
        ).eval()
        with torch.no_grad():
            full = net(a, r, m, c)
            for t in [16, 26]:
                short = net(a[:, :t], r, m[:, :t], c)
                for x, y in zip((*full[0], full[2]), (*short[0], short[2])):
                    torch.testing.assert_close(x[:, :t], y, atol=2e-5, rtol=1e-5)

    def test_folds(self):
        g = np.repeat(np.arange(15), 4)
        ids = np.arange(52)
        seen = []
        for fit, held in folds(ids, g):
            self.assertTrue(set(g[fit]).isdisjoint(g[held]))
            seen.extend(held)
        self.assertEqual(sorted(seen), ids.tolist())

    def test_checkpoint(self):
        from pathlib import Path

        p = Path("reports/nfl/full-17-0/model.pt")
        if p.exists():
            Model(16).load_state_dict(
                torch.load(p, map_location="cpu", weights_only=True)
            )

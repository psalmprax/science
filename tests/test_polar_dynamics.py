import unittest

import numpy as np

from apedp_dyn.polar_dynamics import decompose, polar_residual, reconstruct


class PolarTests(unittest.TestCase):
    def test_gaussian_convergence(self):
        def wave(x, t):
            return np.exp(-x * x / (2 * (1 + 1j * t))) / np.sqrt(1 + 1j * t)

        x = np.linspace(-3, 3, 257)
        z = wave(x, 0.4)
        r, s, _ = decompose(z)
        self.assertLess(abs(reconstruct(r, s) - z).max(), 1e-14)
        a = polar_residual(x, 0.4, wave)
        b = polar_residual(np.linspace(-3, 3, 513), 0.4, wave)
        self.assertLess(b["hj_max"], a["hj_max"] * 0.4)

    def test_nodes(self):
        def wave(x, t):
            return x * np.exp(-x * x / 2) * np.exp(-1.5j * t)

        a = polar_residual(np.linspace(-3, 3, 513), 0.4, wave, potential=lambda x, t: x * x / 2)
        self.assertGreater(a["excluded_nodes"], 0)

"""Unit tests for ablation baselines, NRMSE metrics, and latency benchmarking."""

import unittest

import numpy as np

from benchmark_ablation import (
    GRUBaseline,
    LuGreThermal,
    benchmark_inference_latency,
    compute_metrics,
    fit_coulomb_viscous,
    fit_stateless_mlp,
    fit_stribeck_thermal,
    predict_coulomb_viscous,
    predict_stribeck_thermal,
)
from multijoints import LatentSDESystem, load_config


class BenchmarkAblationTests(unittest.TestCase):
    def test_baselines_and_nrmse_metrics(self):
        rng = np.random.default_rng(0)
        om = rng.uniform(-1.5, 1.5, size=200).astype(np.float32)
        th = rng.uniform(-1.0, 1.0, size=200).astype(np.float32)
        ctx = rng.normal(size=(200, 2)).astype(np.float32)
        tau = (2.0 * np.sign(om) + 0.3 * om + 0.4 * ctx[:, 0]).astype(np.float32)

        w = fit_coulomb_viscous(om, tau)
        m_cv = compute_metrics(predict_coulomb_viscous(w, om), tau)
        self.assertIn("nrmse_range_pct", m_cv)
        self.assertIn("nrmse_peak_pct", m_cv)
        self.assertGreater(m_cv["r2"], 0.85)

        p = fit_stribeck_thermal(om, ctx, tau, steps=80)
        m_st = compute_metrics(predict_stribeck_thermal(p, om, ctx), tau)
        self.assertGreater(m_st["r2"], 0.90)

        mlp = fit_stateless_mlp(th, om, ctx, tau, epochs=3)
        self.assertIsNotNone(mlp)

    def test_inference_latency_runs(self):
        model = LatentSDESystem(load_config("config.json"))
        lat_us = benchmark_inference_latency(model, n_iters=50)
        self.assertGreater(lat_us, 0.0)

    def test_lugre_and_gru_baselines_shapes(self):
        import torch
        om = torch.zeros(2, 20, 1)
        th = torch.zeros(2, 20, 1)
        ctx = torch.zeros(2, 20, 1, 2)
        lugre = LuGreThermal()
        gru = GRUBaseline(hidden=16)
        self.assertEqual(lugre(om, ctx).shape, (2, 20, 1))
        self.assertEqual(gru(th, om, ctx).shape, (2, 20, 1))


if __name__ == "__main__":
    unittest.main()

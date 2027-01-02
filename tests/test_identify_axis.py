"""Tests for full axis identification (delay, J_eff, K_t, Stribeck, K/D tuning) and compact SDE."""

import unittest

import numpy as np

from identify_axis import (
    auto_tune_pd,
    compact_sde_config,
    estimate_delay,
    identify_axis_parameters,
)
from multijoints import LatentSDESystem, load_config


class IdentifyAxisTests(unittest.TestCase):
    def test_delay_inertia_kt_and_stribeck_identification(self):
        dt = 0.01
        t = np.arange(800) * dt
        th = 0.8 * np.sin(2.0 * np.pi * 0.6 * t) + 0.3 * np.sin(2.0 * np.pi * 1.5 * t)
        om = np.gradient(th, dt)
        qdd = np.gradient(om, dt)
        tau_f = (1.1 + 0.4 * np.exp(-((om / 0.08) ** 2))) * np.tanh(om / 0.02) + 0.15 * om
        tau_ideal = 0.045 * qdd + tau_f
        # Introduce 2-step actuator/bus delay: motion at t+2 responds to tau_cmd[t]
        tau_cmd = np.roll(tau_ideal, -2)
        tau_cmd[-2:] = tau_ideal[-1]
        current = tau_cmd / 0.39

        lag = estimate_delay(tau_cmd, om, qdd)
        self.assertEqual(lag, 2)

        res = identify_axis_parameters(th, om, tau_cmd, dt=dt, current=current, fit_steps=350)
        self.assertEqual(res.delay_steps, 2)
        self.assertAlmostEqual(res.j_eff, 0.045, delta=0.015)
        self.assertAlmostEqual(res.k_t, 0.39, delta=1e-4)
        self.assertGreater(res.r2_fit, 0.95)
        # Symplectic stability check on auto-tuned K, D
        self.assertLess(dt * res.d_gain / res.j_eff, 1.5)
        self.assertLess((dt ** 2) * res.k_gain / res.j_eff, 2.0)

    def test_compact_sde_config_parameter_count(self):
        cfg = compact_sde_config(load_config("config.json"), n_joints=1, context_dim=2)
        model = LatentSDESystem(cfg)
        n_params = sum(p.numel() for p in model.parameters())
        self.assertLess(n_params, 5000)


if __name__ == "__main__":
    unittest.main()

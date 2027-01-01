"""Closed-loop MuJoCo compensation and computed-torque regression tests."""

import unittest

import numpy as np

from closed_loop_eval import run_closed_loop_benchmark
from demo_mujoco import make_reference_trajectory
from mujoco_bridge import MuJoCoArmBridge
from multijoints import LatentSDESystem, load_config


class ClosedLoopTests(unittest.TestCase):
    def test_computed_torque_mass_matrix_and_rollout(self):
        cfg = load_config("config.json")
        model = LatentSDESystem(cfg)
        bridge = MuJoCoArmBridge(model, xml_path="assets/arm_6dof.xml")
        M = bridge.get_mass_matrix()
        self.assertEqual(M.shape, (6, 6))
        self.assertTrue(np.allclose(M, M.T, atol=1e-8))
        theta_d, omega_d = make_reference_trajectory(n_steps=6, dt=cfg["physical"]["dt"], n_joints=6)
        alpha_d = np.zeros_like(theta_d)
        hist = bridge.rollout(theta_d, omega_d, alpha_d=alpha_d, friction_mode="compensate")
        self.assertEqual(hist["theta"].shape, (6, 6))
        self.assertTrue(np.isfinite(hist["theta"]).all())

    def test_closed_loop_compensation_reduces_tracking_error(self):
        m_ideal, m_nocomp, m_comp, f_nocomp, f_comp = run_closed_loop_benchmark(epochs=30)
        self.assertLess(m_ideal["rmse_rad"], m_nocomp["rmse_rad"])
        self.assertLess(m_comp["rmse_rad"], m_nocomp["rmse_rad"])
        self.assertLess(f_comp["rmse_rad"], f_nocomp["rmse_rad"] * 0.7)


if __name__ == "__main__":
    unittest.main()

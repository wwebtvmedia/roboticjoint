"""Tests for 1-DoF, 2-DoF (XY), and 6-DoF arm kinematics and MuJoCo consistency."""

import unittest

import mujoco
import numpy as np
import torch

from kinematics import (
    forward_kinematics_1dof,
    forward_kinematics_2dof,
    forward_kinematics_arm6dof,
    inverse_kinematics_1dof,
    inverse_kinematics_2dof,
    inverse_kinematics_arm6dof,
    jacobian_2dof,
    jacobian_arm6dof,
)
from mujoco_bridge import MuJoCoArmBridge
from multijoints import LatentSDESystem, load_config


class KinematicsTests(unittest.TestCase):
    def test_1dof_fk_and_ik_roundtrip(self):
        angles = torch.linspace(-2.5, 2.5, 11)
        for axis in ("x", "y", "z"):
            pos = forward_kinematics_1dof(angles, link_length=0.4, axis=axis)
            self.assertEqual(pos.shape, (11, 3))
            # Radius must equal link_length
            self.assertTrue(torch.allclose(torch.linalg.norm(pos, dim=-1), torch.full((11,), 0.4), atol=1e-6))
            recovered = inverse_kinematics_1dof(pos, axis=axis)
            self.assertTrue(torch.allclose(recovered, angles, atol=1e-5))

    def test_2dof_xy_fk_ik_and_jacobian(self):
        l1, l2 = 0.4, 0.35
        theta = torch.tensor([[0.2, 0.5], [-0.4, 1.1], [1.0, 0.3]], dtype=torch.float64)
        ee, elbow = forward_kinematics_2dof(theta, l1=l1, l2=l2, return_elbow=True)
        self.assertEqual(ee.shape, (3, 2))
        self.assertEqual(elbow.shape, (3, 2))

        # IK roundtrip (elbow_down: theta2 > 0)
        q_rec = inverse_kinematics_2dof(ee, l1=l1, l2=l2, elbow_up=False)
        ee_rec = forward_kinematics_2dof(q_rec, l1=l1, l2=l2)
        self.assertTrue(torch.allclose(ee_rec, ee, atol=1e-6))

        # Finite-difference check on 2-DoF Jacobian
        eps = 1e-6
        J = jacobian_2dof(theta, l1=l1, l2=l2)
        for j in range(2):
            d = torch.zeros_like(theta)
            d[:, j] = eps
            fd = (forward_kinematics_2dof(theta + d, l1=l1, l2=l2) - forward_kinematics_2dof(theta - d, l1=l1, l2=l2)) / (2 * eps)
            self.assertTrue(torch.allclose(J[:, :, j], fd, atol=1e-6))

    def test_arm6dof_fk_matches_mujoco_ee_site(self):
        cfg = load_config("config.json")
        model = LatentSDESystem(cfg)
        bridge = MuJoCoArmBridge(model, xml_path="assets/arm_6dof.xml")
        site_id = bridge.mj_model.site("ee_site").id

        rng = np.random.default_rng(42)
        for _ in range(10):
            q = rng.uniform(-1.2, 1.2, size=6)
            bridge.reset(qpos=q)
            mj_pos = bridge.mj_data.site_xpos[site_id].copy()
            mj_rot = bridge.mj_data.site_xmat[site_id].reshape(3, 3).copy()

            ee_pos, ee_rot, joint_pos = forward_kinematics_arm6dof(
                torch.tensor(q, dtype=torch.float64), return_all=True
            )
            self.assertEqual(joint_pos.shape, (6, 3))
            self.assertTrue(np.allclose(ee_pos.numpy(), mj_pos, atol=1e-6))
            self.assertTrue(np.allclose(ee_rot.numpy(), mj_rot, atol=1e-6))

    def test_arm6dof_jacobian_and_ik(self):
        q = torch.tensor([0.3, 0.4, -0.5, 0.2, -0.3, 0.1], dtype=torch.float64)
        J = jacobian_arm6dof(q)
        eps = 1e-6
        for j in range(6):
            dq = torch.zeros_like(q)
            dq[j] = eps
            p_plus, _ = forward_kinematics_arm6dof(q + dq)
            p_minus, _ = forward_kinematics_arm6dof(q - dq)
            fd = (p_plus - p_minus) / (2 * eps)
            self.assertTrue(torch.allclose(J[:, j], fd, atol=1e-6))

        # IK roundtrip for reachable targets
        q_targets = torch.tensor(
            [[0.4, 0.5, 0.4, -0.2, 0.3, 0.0], [-0.5, 0.2, 0.8, 0.1, -0.4, 0.2]],
            dtype=torch.float64,
        )
        target_pos, _ = forward_kinematics_arm6dof(q_targets)
        q_sol = inverse_kinematics_arm6dof(target_pos, n_iters=120, damping=1e-2, tol=1e-6)
        ee_sol, _ = forward_kinematics_arm6dof(q_sol)
        err = torch.linalg.norm(ee_sol - target_pos, dim=-1)
        self.assertTrue((err < 1e-4).all(), msg=f"IK error too large: {err}")


if __name__ == "__main__":
    unittest.main()

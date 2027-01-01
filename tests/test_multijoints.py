"""Regression tests for the analytical latent-SDE simulator and MuJoCo bridge."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from demo_mujoco import make_reference_trajectory
from mujoco_bridge import MuJoCoArmBridge
from multijoints import (
    LatentSDESystem,
    load_checkpoint,
    load_config,
    save_checkpoint,
    track_gap,
    track_gap_segments,
    train_one_epoch,
    validate,
)


class LatentSDESystemRegressionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config("config.json")

    def model(self, **overrides):
        cfg = copy.deepcopy(self.cfg)
        cfg["model"].update(overrides)
        return LatentSDESystem(cfg)

    def test_standard_unbatched_trajectory(self):
        model = self.model()
        theta = torch.zeros(8, model.n_joints)
        omega = torch.zeros(8, model.n_joints)
        with torch.no_grad():
            result = model.simulate(theta, omega, noise=False)
        self.assertEqual(result.shape, (8, model.n_joints))
        self.assertTrue(torch.isfinite(result).all())

    def test_batched_multijoint_return_all_and_aliases(self):
        model = self.model()
        B, T, N = 2, 10, model.n_joints
        theta_d = torch.linspace(-0.2, 0.2, T).view(1, T, 1).expand(B, T, N).clone()
        omega_d = torch.ones(B, T, N) * 0.1
        with torch.no_grad():
            out = model.simulate(None, None, theta=theta_d, omega=omega_d, noise=False, return_all=True)
        self.assertEqual(set(out.keys()), {"theta", "omega", "z", "tau_f", "tau_cmd"})
        self.assertEqual(out["theta"].shape, (B, T, N))
        self.assertEqual(out["omega"].shape, (B, T, N))
        self.assertEqual(out["z"].shape, (B, T, N, model.z_dim))
        self.assertEqual(out["tau_f"].shape, (B, T, N))
        self.assertEqual(out["tau_cmd"].shape, (B, T, N))
        self.assertTrue((out["tau_f"].abs() <= model.tau_max + 1e-6).all())

    def test_partial_joint_count_and_invalid_shapes(self):
        model = self.model()
        theta_sub = torch.zeros(2, 6, 2)
        omega_sub = torch.zeros(2, 6, 2)
        with torch.no_grad():
            out = model.simulate(theta_sub, omega_sub, noise=False, return_all=True)
        self.assertEqual(out["theta"].shape, (2, 6, 2))
        self.assertTrue((out["tau_f"].abs() <= model.tau_max[:2] + 1e-6).all())

        with self.assertRaises(ValueError):
            model.simulate(torch.zeros(2, 6, model.n_joints + 1), torch.zeros(2, 6, model.n_joints + 1))
        with self.assertRaises(ValueError):
            model.simulate(torch.zeros(2, 6, model.n_joints), torch.zeros(2, 5, model.n_joints))
        with self.assertRaises(ValueError):
            model.simulate(
                torch.zeros(2, 6, model.n_joints),
                torch.zeros(2, 6, model.n_joints),
                theta_real=torch.zeros(2, 5, model.n_joints),
            )

    def test_legacy_batched_single_joint_trajectory(self):
        model = self.model()
        theta = torch.zeros(2, 8)
        omega = torch.zeros(2, 8)
        measured = torch.zeros(2, 8)
        with torch.no_grad():
            result = model.simulate(theta, omega, theta_real=measured, noise=False)
        self.assertEqual(result.shape, (2, 8))
        self.assertTrue(torch.isfinite(result).all())

    def test_one_dimensional_single_joint_trajectory(self):
        model = self.model()
        theta = torch.zeros(8)
        omega = torch.zeros(8)
        with torch.no_grad():
            result = model.simulate(theta, omega, noise=False)
        self.assertEqual(result.shape, (8,))
        self.assertTrue(torch.isfinite(result).all())

    def test_reencode_every_is_applied(self):
        measured = torch.zeros(12, self.cfg["physical"]["n_joints"])
        measured[:, 0] = torch.linspace(0.0, 0.2, measured.shape[0])
        outputs = []
        for reencode_every in (0, 3):
            torch.manual_seed(123)
            model = self.model(reencode_every=reencode_every)
            with torch.no_grad():
                outputs.append(
                    model.simulate(
                        torch.zeros_like(measured),
                        torch.zeros_like(measured),
                        theta_real=measured,
                        noise=False,
                    )
                )
        self.assertFalse(torch.equal(outputs[0], outputs[1]))

    def test_encode_window_variants_and_validation(self):
        model = self.model()
        with torch.no_grad():
            z_short = model.encode_window(torch.zeros(1, 1, model.n_joints))
            z_long = model.encode_window(
                torch.zeros(2, model.window + 10, model.n_joints),
                torch.zeros(2, model.window + 10, model.n_joints),
            )
            # Vérifie que omega_d_hist=None utilise dt (rad/s) et correspond à omega_d_hist explicite
            ramp = torch.linspace(0.0, 0.1, 11).view(1, 11, 1).expand(1, 11, model.n_joints)
            omega_expected = (ramp[:, -1:, :] - ramp[:, :1, :]) / (10 * model.h)
            z_inferred = model.encode_window(ramp)
            z_explicit = model.encode_window(ramp, omega_expected.expand_as(ramp))
            self.assertTrue(torch.allclose(z_inferred, z_explicit, atol=1e-6))
        self.assertEqual(z_short.shape, (1, model.n_joints, model.z_dim))
        self.assertEqual(z_long.shape, (2, model.n_joints, model.z_dim))

        with self.assertRaises(ValueError):
            model.encode_window(torch.zeros(model.n_joints))
        with self.assertRaises(ValueError):
            model.encode_window(torch.zeros(1, 0, model.n_joints))
        with self.assertRaises(ValueError):
            model.encode_window(torch.zeros(1, 4, model.n_joints), torch.zeros(1, 3, model.n_joints))

    def test_sde_parameters_are_positive(self):
        model = self.model()
        self.assertGreater(model.alpha0.item(), 0.0)
        self.assertGreater(model.alpha1.item(), 0.0)
        self.assertGreater(model.beta.item(), 0.0)
        omega = torch.tensor([-2.0, 0.0, 2.0])
        self.assertTrue((model.alpha(omega) > 0.0).all())
        self.assertTrue((model.sigma(omega) > 0.0).all())

    def test_metrics_training_and_checkpoint_roundtrip(self):
        model = self.model()
        B, T, N = 2, 12, model.n_joints
        theta_d = torch.zeros(B, T, N)
        omega_d = torch.zeros(B, T, N)
        omega_d[:, :6, :] = 0.2
        theta_real = torch.ones(B, T, N) * 0.05

        seg = track_gap_segments(torch.zeros_like(theta_real), theta_real, omega_d, threshold=0.05)
        self.assertAlmostEqual(seg["track_gap_total"], 0.0025, places=6)
        self.assertAlmostEqual(seg["track_gap_stop"], 0.0025, places=6)
        self.assertAlmostEqual(seg["track_gap_move"], 0.0025, places=6)
        self.assertAlmostEqual(track_gap(torch.zeros(4), torch.ones(4), reduction="sum").item(), 4.0)

        loader = DataLoader(
            [{"theta": theta_real[i], "theta_d": theta_d[i], "omega_d": omega_d[i]} for i in range(B)],
            batch_size=2,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss = train_one_epoch(model, loader, optimizer, "cpu")
        val = validate(model, loader, "cpu")
        val_empty = validate(model, [], "cpu")
        self.assertTrue(np.isfinite(loss))
        self.assertIn("track_gap_total", val)
        self.assertEqual(val_empty["track_gap_total"], 0.0)

        # Vérifie l'alignement temporel à t=0 (theta_sim[:, 0] == theta_real[:, 0])
        with torch.no_grad():
            sim_aligned = model.simulate(theta_d, omega_d, theta_real=theta_real, noise=False)
            self.assertTrue(torch.allclose(sim_aligned[:, 0], theta_real[:, 0]))

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = str(Path(tmpdir) / "ckpt.pt")
            save_checkpoint(model, optimizer, None, 3, self.cfg, ckpt_path)
            model2 = self.model()
            epoch, loaded_cfg = load_checkpoint(model2, path=ckpt_path, device="cpu")
            self.assertEqual(epoch, 3)
            self.assertEqual(loaded_cfg["physical"]["n_joints"], model.n_joints)
            for p1, p2 in zip(model.parameters(), model2.parameters()):
                self.assertTrue(torch.equal(p1, p2))


class MuJoCoRegressionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config("config.json")
        self.model = LatentSDESystem(self.cfg)
        self.bridge = MuJoCoArmBridge(self.model, xml_path="assets/arm_6dof.xml")

    def test_rollout_shapes_and_finite_state(self):
        theta_d, omega_d = make_reference_trajectory(
            n_steps=8,
            dt=self.cfg["physical"]["dt"],
            n_joints=self.model.n_joints,
        )
        for mode in ("simulate", "compensate", "none"):
            result = self.bridge.rollout(theta_d, omega_d, friction_mode=mode, noise=False)
            self.assertEqual(result["theta"].shape, (8, self.model.n_joints))
            self.assertEqual(result["omega"].shape, (8, self.model.n_joints))
            self.assertEqual(result["z"].shape, (8, self.model.n_joints, self.model.z_dim))
            for key in ("theta", "omega", "z", "tau_f", "tau_cmd"):
                self.assertTrue(np.isfinite(result[key]).all(), msg=f"{mode}:{key}")
            if mode == "none":
                self.assertTrue(np.allclose(result["tau_f"], 0.0))

    def test_bridge_validation_errors(self):
        with self.assertRaises(FileNotFoundError):
            MuJoCoArmBridge(self.model, xml_path="assets/nonexistent.xml")

        theta_d, omega_d = make_reference_trajectory(n_steps=2, dt=self.cfg["physical"]["dt"], n_joints=6)
        with self.assertRaises(ValueError):
            self.bridge.rollout(theta_d, omega_d, friction_mode="invalid")


if __name__ == "__main__":
    unittest.main()

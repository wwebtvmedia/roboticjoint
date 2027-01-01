"""Tests for real-dataset loaders and stable PD gain configuration."""

import csv
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from multijoints import LatentSDESystem, load_config, train_one_epoch, validate
from train_real_data import (
    evaluate_torque,
    load_tlgms_dataset,
    load_tlgms_torque_dataset,
    make_stable_config,
    rollout_friction_torque,
)


class RealDataLoaderTests(unittest.TestCase):
    def test_tlgms_zip_loader_and_training(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "TL-GMS_dataset.zip"
            t = np.linspace(0.0, 2.0 * np.pi, 320)
            with zipfile.ZipFile(zip_path, "w") as zf:
                for split in ("j2_train.csv", "j2_val.csv"):
                    csv_path = Path(tmpdir) / split
                    with open(csv_path, "w", newline="", encoding="utf-8") as f:
                        w = csv.writer(f)
                        w.writerow(["time", "joint_angle", "velocity", "friction_torque"])
                        for i, ti in enumerate(t):
                            w.writerow([i / 30.0, float(0.5 * np.sin(ti)), float(0.5 * np.cos(ti)), 0.1])
                    zf.write(csv_path, arcname=split)

            train_ds, val_ds = load_tlgms_dataset(str(zip_path), dt=1.0 / 30.0, seq_len=100)
            self.assertEqual(len(train_ds), 3)
            self.assertEqual(len(val_ds), 3)
            self.assertEqual(train_ds[0]["theta"].shape, (100, 1))

            cfg = make_stable_config(load_config("config.json"), dt=1.0 / 30.0, n_joints=1)
            model = LatentSDESystem(cfg)
            train_loader = DataLoader(train_ds, batch_size=2)
            val_loader = DataLoader(val_ds, batch_size=3)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            loss = train_one_epoch(model, train_loader, opt, "cpu")
            val_m = validate(model, val_loader, "cpu")
            self.assertTrue(np.isfinite(loss))
            self.assertTrue(np.isfinite(val_m["track_gap_total"]))

    def test_tlgms_torque_loader_and_rollout(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "TL-GMS_dataset.zip"
            t = np.linspace(0.0, 2.0 * np.pi, 160)
            with zipfile.ZipFile(zip_path, "w") as zf:
                for split in ("J2_train.csv", "J2_validation.csv"):
                    csv_path = Path(tmpdir) / split
                    with open(csv_path, "w", newline="", encoding="utf-8") as f:
                        w = csv.writer(f)
                        w.writerow(["time", "dt", "q1", "q2", "q3", "q4", "q5", "q6", "velocity", "temperature", "load", "target", "valid", "reset"])
                        for i, ti in enumerate(t):
                            v = float(0.8 * np.cos(ti))
                            tau = float(4.5 * np.tanh(3.0 * v))
                            w.writerow([i / 30.0, 1 / 30.0, 0.0, float(0.8 * np.sin(ti)), 0.0, 0.0, 0.0, 0.0, v, 40.0, 0.0, tau, 1, 1 if i == 0 else 0])
                    zf.write(csv_path, arcname=split)

            train_ds, val_ds = load_tlgms_torque_dataset(str(zip_path), seq_len=150)
            self.assertEqual(len(train_ds), 1)
            self.assertEqual(len(val_ds), 1)
            self.assertEqual(train_ds[0]["context"].shape, (150, 1, 2))
            self.assertEqual(train_ds[0]["init_theta"].shape, (64, 1))
            self.assertEqual(train_ds[0]["init_omega"].shape, (64, 1))
            cfg = make_stable_config(load_config("config.json"), dt=1.0 / 30.0, n_joints=1)
            cfg["physical"]["tau_max"] = [12.0]
            cfg["model"]["decoder"]["context_dim"] = 2
            model = LatentSDESystem(cfg)
            pred = rollout_friction_torque(
                model,
                train_ds[0]["theta"].unsqueeze(0),
                train_ds[0]["omega"].unsqueeze(0),
                context=train_ds[0]["context"].unsqueeze(0),
                init_theta=train_ds[0]["init_theta"].unsqueeze(0),
                init_omega=train_ds[0]["init_omega"].unsqueeze(0),
                noise=False,
            )
            self.assertEqual(pred.shape, (1, 150, 1))
            metrics = evaluate_torque(model, DataLoader(val_ds, batch_size=1))
            self.assertIn("rmse_nm", metrics)
            self.assertIn("r2", metrics)


if __name__ == "__main__":
    unittest.main()

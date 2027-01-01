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
from train_real_data import load_tlgms_dataset, make_stable_config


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


if __name__ == "__main__":
    unittest.main()

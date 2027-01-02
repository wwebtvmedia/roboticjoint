"""Unit tests for the STM32 Nucleo + X-NUCLEO-IHM16M1 gimbal BLDC bench."""

import tempfile
import unittest
from pathlib import Path

from ihm16m1_bench import run_bench_pipeline, save_bench_csv, simulate_gimbal_telemetry


class IHM16M1BenchTests(unittest.TestCase):
    def test_simulated_gimbal_bench_pipeline(self):
        rows = simulate_gimbal_telemetry(duration_s=10.0, dt=0.01)
        self.assertEqual(len(rows), 1000)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = str(Path(tmpdir) / "ihm16m1_test.csv")
            save_bench_csv(rows, csv_path)
            self.assertTrue(Path(csv_path).exists())

        axis_sum, sde_sum = run_bench_pipeline(rows, dt=0.01, epochs=25)
        self.assertGreater(axis_sum["axis_r2"], 0.90)
        self.assertGreater(sde_sum["val_r2"], 0.75)
        self.assertLess(sde_sum["n_params"], 5000)


if __name__ == "__main__":
    unittest.main()

"""Tests for Steadywin GIM4305-10 MIT CAN protocol packing and dry-run loops."""

import tempfile
import unittest
from pathlib import Path

from gim4305_can import (
    GIM4305Controller,
    GIM4305Limits,
    float_to_uint,
    pack_mit_command,
    record_excitation,
    run_closed_loop_compensation,
    uint_to_float,
    unpack_mit_feedback,
)


class GIM4305Tests(unittest.TestCase):
    def test_mit_can_packing_and_unpacking_roundtrip(self):
        limits = GIM4305Limits()
        frame = pack_mit_command(p_des=1.25, v_des=-3.5, kp=50.0, kd=1.2, t_ff=0.8, limits=limits)
        self.assertEqual(len(frame), 8)

        # Build a matching feedback frame for pos=1.25, vel=-3.5, tau=0.8
        p_int = float_to_uint(1.25, limits.p_min, limits.p_max, 16)
        v_int = float_to_uint(-3.5, limits.v_min, limits.v_max, 12)
        t_int = float_to_uint(0.8, limits.t_min, limits.t_max, 12)
        fb = bytes([
            0x01,
            (p_int >> 8) & 0xFF,
            p_int & 0xFF,
            (v_int >> 4) & 0xFF,
            ((v_int & 0x0F) << 4) | ((t_int >> 8) & 0x0F),
            t_int & 0xFF,
        ])
        mid, pos, vel, tau = unpack_mit_feedback(fb, limits)
        self.assertEqual(mid, 1)
        self.assertAlmostEqual(pos, 1.25, delta=1e-3)
        self.assertAlmostEqual(vel, -3.5, delta=0.05)
        self.assertAlmostEqual(tau, 0.8, delta=0.01)

    def test_dry_run_record_and_closed_loop_control(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = str(Path(tmpdir) / "gim4305.csv")
            ctrl_rec = GIM4305Controller(dry_run=True)
            record_excitation(ctrl_rec, csv_path, duration_s=0.1, dt=0.01)
            self.assertTrue(Path(csv_path).exists())
            lines = Path(csv_path).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 11)  # header + 10 steps

        ctrl_run = GIM4305Controller(dry_run=True)
        run_closed_loop_compensation(ctrl_run, ckpt_path=None, duration_s=0.1, dt=0.01)


if __name__ == "__main__":
    unittest.main()

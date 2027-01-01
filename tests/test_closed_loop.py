"""Closed-loop MuJoCo compensation regression test."""

import unittest

from closed_loop_eval import run_closed_loop_benchmark


class ClosedLoopTests(unittest.TestCase):
    def test_closed_loop_compensation_reduces_tracking_error(self):
        m_ideal, m_nocomp, m_comp, f_nocomp, f_comp = run_closed_loop_benchmark(epochs=30)
        self.assertLess(m_ideal["rmse_rad"], m_nocomp["rmse_rad"])
        self.assertLess(m_comp["rmse_rad"], m_nocomp["rmse_rad"])
        self.assertLess(f_comp["rmse_rad"], f_nocomp["rmse_rad"] * 0.7)


if __name__ == "__main__":
    unittest.main()

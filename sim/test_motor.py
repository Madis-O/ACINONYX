#test_motor.py  Unit tests for sim/motor.py
# The ladder step 4 checks: stall at w=0, zero at w0, regen side symmetric, w0 scales with V, plus sag + regen clamp. python -m unittest sim/test_motor.py
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import motor  # noqa: E402

A, B = motor.load_cfg()


class MotorTests(unittest.TestCase):
    def test_stall_at_zero_speed(self):
        self.assertAlmostEqual(motor.clip(1e4, 0.0, A, 48.0), A["tau_peak"])
        self.assertAlmostEqual(motor.clip(-1e4, 0.0, A, 48.0), -A["tau_peak"])

    def test_no_push_at_w0(self):
        w0 = motor.w0(A, 48.0)
        self.assertAlmostEqual(motor.clip(1e4, w0, A, 48.0), 0.0)
        self.assertLess(motor.clip(1e4, 1.2 * w0, A, 48.0), 0.0)   # past w0 it has to brake

    def test_regen_side_symmetric(self):
        for w in np.linspace(-30, 30, 13):
            self.assertAlmostEqual(motor.clip(-1e4, w, A, 60.0), -motor.clip(1e4, -w, A, 60.0))

    def test_w0_scales_with_voltage(self):
        self.assertAlmostEqual(motor.w0(A, A["v_nominal"]), A["w_noload"])
        self.assertAlmostEqual(motor.w0(A, 1.25 * A["v_nominal"]), A["w_noload"] * 1.25)

    def test_derive_from_ratio(self):
        a = motor.derive(A, ratio=5.0)
        self.assertAlmostEqual(a["tau_peak"] * 2, motor.derive(A, ratio=10.0)["tau_peak"])
        self.assertAlmostEqual(a["w_noload"], 2 * motor.derive(A, ratio=10.0)["w_noload"])

    def test_armature_fails_loud_without_rotor(self):
        with self.assertRaises(SystemExit):
            motor.armature(dict(A, rotor_inertia_kgm2=0.0))
        self.assertAlmostEqual(motor.armature(dict(A, rotor_inertia_kgm2=1e-4)), A["ratio"] ** 2 * 1e-4)

    def test_bus_sags_under_load(self):
        v, i, _ = motor.bus(3000.0, B)
        self.assertLess(v, B["v_oc"])
        self.assertAlmostEqual(v, B["v_oc"] - i * B["r_pack_ohm"])
        with self.assertRaises(SystemExit):
            motor.bus(1e6, B)

    def test_regen_clamped(self):
        tau, v, i = motor.step([-100.0, -100.0], [20.0, 20.0], A, B, 60.0)   # both joints braking hard
        self.assertGreaterEqual(i, -B["regen_max_a"] - 1e-9)
        self.assertGreater(v, B["v_oc"])
        self.assertAlmostEqual(float(np.sum(tau * 20.0)), i * v, places=6)


if __name__ == "__main__":
    unittest.main()

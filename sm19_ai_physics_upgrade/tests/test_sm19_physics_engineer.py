import importlib.util
import math
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "quadro_quantum_cyprus" / "quadro_quantum_cyprus" / "sm19_physics_engineer.py"
spec = importlib.util.spec_from_file_location("sm19_physics_engineer", MODULE)
engineer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engineer)

class BlackHoleFormulaTests(unittest.TestCase):
    def test_schwarzschild_ten_solar_masses(self):
        result = engineer.solve_black_hole_physics({"mass_solar": 10, "dimensionless_spin": 0})
        d = result["derived"]
        self.assertAlmostEqual(d["schwarzschild_radius_m"], 29533.3938207, places=5)
        self.assertAlmostEqual(d["equatorial_isco_radius_m"] / d["gravitational_radius_rg_m"], 6.0, places=12)
        self.assertAlmostEqual(d["schwarzschild_photon_sphere_radius_m"] / d["gravitational_radius_rg_m"], 3.0, places=12)

    def test_kerr_prograde_isco(self):
        result = engineer.solve_black_hole_physics({"mass_solar": 10, "dimensionless_spin": 0.9, "orbit_orientation": "prograde"})
        d = result["derived"]
        self.assertAlmostEqual(d["equatorial_isco_radius_m"] / d["gravitational_radius_rg_m"], 2.320883041761887, places=10)
        self.assertLess(d["kerr_outer_horizon_radius_boyer_lindquist_m"], d["schwarzschild_radius_m"])

    def test_kerr_retrograde_isco(self):
        result = engineer.solve_black_hole_physics({"mass_solar": 10, "dimensionless_spin": 0.9, "orbit_orientation": "retrograde"})
        d = result["derived"]
        self.assertGreater(d["equatorial_isco_radius_m"] / d["gravitational_radius_rg_m"], 6.0)

    def test_disk_flux_not_calculated_inside_isco(self):
        result = engineer.solve_black_hole_physics({"mass_solar": 10, "disk_radius_rg": 5, "mass_accretion_rate_kg_s": 1e12})
        self.assertEqual(result["derived"]["disk_flux_status"], "not_calculated_radius_inside_or_at_ISCO")
        self.assertNotIn("newtonian_thin_disk_local_flux_W_m2", result["derived"])

    def test_invalid_spin_rejected(self):
        with self.assertRaises(ValueError):
            engineer.solve_black_hole_physics({"mass_solar": 10, "dimensionless_spin": 1.0})

    def test_missing_mass_is_not_invented(self):
        result = engineer.solve_black_hole_physics({})
        self.assertEqual(result["status"], "missing_inputs")
        self.assertEqual(result["derived"], {})

    def test_all_numeric_outputs_finite(self):
        result = engineer.solve_black_hole_physics({"mass_solar": 10, "dimensionless_spin": 0.7,
            "eddington_ratio": 0.03, "radiative_efficiency": 0.1, "disk_radius_rg": 12})
        for value in result["derived"].values():
            if isinstance(value, (int, float)):
                self.assertTrue(math.isfinite(value))

if __name__ == "__main__":
    unittest.main()

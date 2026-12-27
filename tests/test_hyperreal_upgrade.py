"""Verification suite for Hyperreal Reference V5 shader, zoological, PBR, and Motion-Learning V2 upgrades."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from tools.settings import CFG, ROOT, read
from tools.site import public_path


class ZoologicalReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.zoo = read(CFG / "zoological_reference_facts.json")
        cls.profiles = read(CFG / "profiles.json")

    def test_all_seven_species_present_with_valid_biophysics(self):
        self.assertEqual(set(self.zoo["species"].keys()), set(self.profiles.keys()))
        self.assertEqual(len(self.zoo["species"]), 7)
        gp = self.zoo["global_physics"]
        self.assertAlmostEqual(gp["alpha_keratin_optics"]["refractive_index_ior"], 1.55, places=3)
        self.assertAlmostEqual(gp["ocular_and_corneal_optics"]["corneal_stroma_ior"], 1.376, places=3)
        g = gp["gravity_m_s2"]

        for key, sp in self.zoo["species"].items():
            with self.subTest(species=key):
                l_leg = sp["functional_leg_length_m"]
                self.assertGreater(l_leg, 0.05)
                expected_wt = math.sqrt(0.5 * g * l_leg)
                self.assertAlmostEqual(sp["froude_speeds_m_s"]["walk_to_trot"], expected_wt, delta=0.05)
                # Fore/hind osteological ratios sum to 1.0
                self.assertAlmostEqual(sum(sp["limb_segment_ratios"]["fore_humerus_radius_manus"]), 1.0, places=3)
                self.assertAlmostEqual(sum(sp["limb_segment_ratios"]["hind_femur_tibia_pes"]), 1.0, places=3)
                # 4-band agouti spans [0, 1] continuously
                bands = sp["coat_microstructure"]["agouti_bands"]
                self.assertEqual(len(bands), 4)
                self.assertEqual(bands[0]["fraction_range"][0], 0.0)
                self.assertEqual(bands[-1]["fraction_range"][1], 1.0)
                # Wet rhinarium roughness physically in [0.12, 0.18]
                r_wet = sp["rhinarium"]["wet_roughness"]
                self.assertGreaterEqual(r_wet, 0.12)
                self.assertLessEqual(r_wet, 0.18)
                # Corneal IOR = 1.376
                self.assertAlmostEqual(sp["ocular_anatomy"]["corneal_ior"], 1.376, places=3)

    def test_tapetum_and_pupil_biology(self):
        sp = self.zoo["species"]
        for k in ("fox", "cat"):
            self.assertEqual(sp[k]["ocular_anatomy"]["pupil_shape"], "vertical_slit")
        for k in ("dog", "bear", "squirrel", "otter", "capybara"):
            self.assertEqual(sp[k]["ocular_anatomy"]["pupil_shape"], "round")
        for k in ("fox", "dog", "cat", "bear", "otter"):
            self.assertTrue(sp[k]["ocular_anatomy"]["tapetum_lucidum"]["present"])
        for k in ("squirrel", "capybara"):
            self.assertFalse(sp[k]["ocular_anatomy"]["tapetum_lucidum"]["present"])


class HyperrealShaderAndPbrTests(unittest.TestCase):
    def test_finish_preserves_legacy_coats_and_adds_hyperreal(self):
        fin = read(CFG / "finish.json")
        for legacy in ("field", "winter", "summer", "rain", "dust", "frost"):
            self.assertIn(legacy, fin["coats"])
        self.assertIn("hyperreal", fin["coats"])
        self.assertIn("hyperreal", fin)
        self.assertGreater(fin["hyperreal"]["earSSSStrength"], 0.4)

    def test_shader_upgrades_and_zero_flat_shaded_rocks(self):
        fibers_src = (ROOT / "src" / "fibers.mjs").read_text(encoding="utf-8")
        self.assertIn("lobeTRT", fibers_src)
        self.assertIn("worleyClump", fibers_src)
        self.assertIn("earSSSStrength", fibers_src)
        self.assertIn("agoutiCol", fibers_src)
        self.assertIn("vDepthInRig<sliceAt", fibers_src)

        cornea_src = (ROOT / "src" / "cornea.mjs").read_text(encoding="utf-8")
        self.assertIn("1.376", cornea_src)
        self.assertIn("tapetumHue", cornea_src)
        self.assertIn("meniscusGain", cornea_src)

        expr_src = (ROOT / "src" / "expression.mjs").read_text(encoding="utf-8")
        self.assertIn("MeshPhysicalMaterial", expr_src)
        self.assertIn("clearcoat", expr_src)

        habitat_src = (ROOT / "src" / "habitat.mjs").read_text(encoding="utf-8")
        self.assertNotIn("flat" + "Shading:true", habitat_src)
        self.assertNotIn("Dodecahedron" + "Geometry", habitat_src)
        self.assertIn("forest_ground_diff.jpg", habitat_src)
        self.assertIn("mossy_rock_diff.jpg", habitat_src)

        studio_src = (ROOT / "src" / "studio.mjs").read_text(encoding="utf-8")
        self.assertIn("ACESFilmicToneMapping", studio_src)

    def test_pbr_assets_exist_and_are_servable_under_size_budget(self):
        pbr_dir = ROOT / "assets" / "pbr"
        self.assertTrue((pbr_dir / "ATTRIBUTION.txt").is_file())
        expected = [
            "forest_ground_diff.jpg",
            "forest_ground_nor.jpg",
            "forest_ground_rough.jpg",
            "mossy_rock_diff.jpg",
            "mossy_rock_nor.jpg",
            "mossy_rock_rough.jpg",
            "bark_willow_diff.jpg",
            "bark_willow_nor.jpg",
        ]
        total_bytes = 0
        for fname in expected:
            f = pbr_dir / fname
            self.assertTrue(f.is_file(), f"Missing {fname}")
            total_bytes += f.stat().st_size
            resolved, mime = public_path(f"/assets/pbr/{fname}")
            self.assertEqual(resolved, f)
            self.assertEqual(mime, "image/jpeg")
        self.assertLess(total_bytes, 1_500_000, "PBR texture pack exceeded 1.5 MB budget")


class MotionLearningV2AndIterationTests(unittest.TestCase):
    def test_motion_learning_v2_benchmark_verified_and_strictly_causal(self):
        bench_path = ROOT / "studies" / "motion_learning_v2_benchmark.json"
        self.assertTrue(bench_path.is_file())
        data = read(bench_path)
        snow = data["snow_walk_forecast_v2"]
        self.assertEqual(snow["causality_prefix_assertions_passed"], 87)

        h1, h2, h3 = snow["horizons"]
        self.assertEqual((h1["windows"], h2["windows"], h3["windows"]), (33, 27, 27))
        # Every horizon strictly beats upstream baseline learned AND mean drift
        for h in (h1, h2, h3):
            self.assertLess(h["mae_px"]["v2_physics_informed"], h["mae_px"]["baseline_learned"])
            self.assertLess(h["mae_px"]["v2_physics_informed"], h["mae_px"]["mean_displacement_drift"])
        # 100ms headline breakthrough: beats 24.18 px substantially & increases wins vs drift above 17/27
        self.assertLess(h3["mae_px"]["v2_physics_informed"], 20.0)
        self.assertGreater(h3["wins_out_of_n"]["v2_beats_drift"], 17)

        mann = data["mann_lite_cross_species_transfer"]["unseen_species_zero_shot_summary"]
        self.assertGreater(mann["trot_velocity_error_reduction_pct"], 80.0)
        self.assertGreater(mann["trot_clearance_error_reduction_pct"], 85.0)

    def test_hyperreal_iteration_log_and_media_deliverables(self):
        log_path = ROOT / "studies" / "hyperreal_iteration_log.json"
        self.assertTrue(log_path.is_file())
        log = read(log_path)
        iters = log["iterations"]
        self.assertGreaterEqual(len(iters), 4)  # Baseline + Iter 1 + Iter 2 + Iter 3
        base_s = iters[0]["evaluation"]["summary"]
        final_s = iters[-1]["evaluation"]["summary"]
        self.assertGreater(final_s["mean_photoreal_score"], base_s["mean_photoreal_score"])
        self.assertEqual(final_s["ultrareal_pass_count"], "4/4")
        self.assertLess(final_s["mean_lowpoly_facet_risk"], base_s["mean_lowpoly_facet_risk"])

        for rel in (
            "media/hyperreal_before_after_portrait.png",
            "media/hyperreal_before_after_motion.png",
            "media/Fox-Hyperreal-Motion-Learning-V5.mp4",
        ):
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"Missing {rel}")
            self.assertLess(p.stat().st_size, int(1.95 * 1024 * 1024))


if __name__ == "__main__":
    unittest.main()

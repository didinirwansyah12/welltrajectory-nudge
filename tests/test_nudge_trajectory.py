"""Nudging checks for Well Trajectory_DeepSk.py.

Run from the repository root:

    python3 tests/test_nudge_trajectory.py
"""

import importlib.util
import io
import logging
import math
import pickle
import sys
import unittest
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

logging.disable(logging.CRITICAL)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
APP_PATH = ROOT / "Well Trajectory_DeepSk.py"


def load_app():
    spec = importlib.util.spec_from_file_location("well_trajectory_deepsk", APP_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


APP = load_app()

# Same surface and target the planner shows by default.
SURFACE_N = 9202757.149
SURFACE_E = 377233.268
RKB = 1000.0
TARGET_N = 9202081.409
TARGET_E = 377153.018
TARGET_Z = -1690.74


def minimum_curvature_step(inc1, azi1, inc2, azi2, delta_md):
    """Independent minimum-curvature step. Angles are degrees."""
    i1 = math.radians(inc1)
    i2 = math.radians(inc2)
    a1 = math.radians(azi1)
    a2 = math.radians(azi2)
    dogleg = math.acos(max(-1.0, min(1.0,
        math.cos(i2 - i1) - math.sin(i1) * math.sin(i2) * (1.0 - math.cos(a2 - a1))
    )))
    ratio = 1.0 if abs(dogleg) < 1e-12 else (2.0 / dogleg) * math.tan(dogleg / 2.0)
    north = (delta_md / 2.0) * (math.sin(i1) * math.cos(a1) + math.sin(i2) * math.cos(a2)) * ratio
    east = (delta_md / 2.0) * (math.sin(i1) * math.sin(a1) + math.sin(i2) * math.sin(a2)) * ratio
    tvd = (delta_md / 2.0) * (math.cos(i1) + math.cos(i2)) * ratio
    return north, east, tvd


def exact_nudge_target(nudge_start, nudge_azi, nudge_inc, nudge_bur, kop, final_inc, final_azi, bur, tangent_len, rkb=RKB):
    """Target coordinates of a known nudge, hold, curve and tangent."""
    nudge = APP._nudge_section(nudge_start, nudge_inc, nudge_azi, nudge_bur)
    held = APP._hold_to_kop(nudge, kop)
    phi = float(APP._dogleg_rad_arrays(
        math.radians(nudge_inc), math.radians(nudge_azi),
        math.radians(final_inc), math.radians(final_azi),
    ))
    curve_len = 0.0 if phi < 1e-12 else phi / (math.radians(bur) / 30.0)
    d_n, d_e, d_v = APP._arc_displacement(
        math.radians(nudge_inc), math.radians(nudge_azi),
        math.radians(final_inc), math.radians(final_azi),
        curve_len,
    )
    inc_f = math.radians(final_inc)
    azi_f = math.radians(final_azi)
    north = held["north"] + float(d_n) + tangent_len * math.sin(inc_f) * math.cos(azi_f)
    east = held["east"] + float(d_e) + tangent_len * math.sin(inc_f) * math.sin(azi_f)
    tvd = held["tvd"] + float(d_v) + tangent_len * math.cos(inc_f)
    return north, east, rkb - tvd


class RequirementsTest(unittest.TestCase):
    def test_requirements_cover_the_app(self):
        requirements = [
            line.split(">=")[0].split("==")[0].strip()
            for line in (ROOT / "requirements.txt").read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        for package in ("streamlit", "pandas", "numpy", "matplotlib", "xlsxwriter", "jinja2"):
            self.assertIn(package, requirements)
        import numpy
        import streamlit
        import xlsxwriter
        self.assertTrue(numpy.__version__)
        self.assertTrue(streamlit.__version__)
        self.assertTrue(xlsxwriter.__version__)


class JTypeUnchangedTest(unittest.TestCase):
    def test_nudging_off_matches_original_output(self):
        summary, detailed, hd_target, delta_h, adjusted = APP.calculate_trajectory(
            SURFACE_N, SURFACE_E, RKB, TARGET_N, TARGET_E, TARGET_Z,
            500.0, 2.5, 30.0, "nearest", 0.0,
        )
        golden_summary = pd.read_json(FIXTURES / "golden_summary.json")
        golden_detailed = pd.read_json(FIXTURES / "golden_detailed.json")
        pd.testing.assert_frame_equal(
            summary.reset_index(drop=True),
            golden_summary.reset_index(drop=True),
            check_dtype=False,
            atol=1e-6,
            rtol=1e-6,
        )
        pd.testing.assert_frame_equal(
            detailed.reset_index(drop=True),
            golden_detailed.reset_index(drop=True),
            check_dtype=False,
            atol=1e-6,
            rtol=1e-6,
        )
        meta = pd.read_json(FIXTURES / "golden_meta.json", typ="series")
        self.assertAlmostEqual(hd_target, float(meta["hd"]), places=6)
        self.assertAlmostEqual(delta_h, float(meta["delta_h"]), places=6)
        self.assertFalse(adjusted)

        _, _, _, _, adjusted_low = APP.calculate_trajectory(
            SURFACE_N, SURFACE_E, RKB, TARGET_N, TARGET_E, TARGET_Z,
            500.0, 2.5, 30.0, "custom", 100.0,
        )
        _, _, _, _, adjusted_high = APP.calculate_trajectory(
            SURFACE_N, SURFACE_E, RKB, TARGET_N, TARGET_E, TARGET_Z,
            500.0, 2.5, 30.0, "custom", 4000.0,
        )
        self.assertTrue(adjusted_low)
        self.assertFalse(adjusted_high)


class NudgedDesignTest(unittest.TestCase):
    def _run(self, method, north, east, depth, **kwargs):
        return APP.calculate_nudged_trajectory(
            0.0, 0.0, RKB, north, east, depth,
            200.0, 35.0, 8.0, 2.0,
            method,
            td_mode=kwargs.get("td_mode", "nearest"),
            custom_td=kwargs.get("custom_td", 0.0),
            kop=kwargs.get("kop"),
            bur=kwargs.get("bur"),
            target_inc=kwargs.get("target_inc"),
        )

    def test_three_methods_land_on_target(self):
        designs = [
            ("KOP + Inclination", dict(kop=500.0, final_inc=30.0, final_azi=192.0, bur=1.2, tangent_len=1700.0),
             dict(kop=500.0, target_inc=30.0, bur=None)),
            ("KOP + BUR", dict(kop=600.0, final_inc=32.0, final_azi=200.0, bur=2.5, tangent_len=1500.0),
             dict(kop=600.0, target_inc=None, bur=2.5)),
            ("Inclination + BUR", dict(kop=900.0, final_inc=30.0, final_azi=190.0, bur=2.0, tangent_len=1600.0),
             dict(kop=None, target_inc=30.0, bur=2.0)),
        ]
        for method, built, solve in designs:
            north, east, depth = exact_nudge_target(
                200.0, 35.0, 8.0, 2.0, **built,
            )
            summary, detailed, distance, adjusted = self._run(method, north, east, depth, **solve)
            self.assertLess(distance, 0.1, msg=f"{method} missed by {distance:.4f} m")
            self.assertFalse(adjusted)
            self.assertEqual(
                summary["Parameter"].tolist(),
                ["RKB", "Nudge Start", "Nudge End", "KOP", "EOB", "Target", "TD"],
            )
            self.assertIn("Nudge Start", detailed["Parameter"].tolist())
            self.assertIn("Nudge End", detailed["Parameter"].tolist())
            nudge_end = summary.loc[summary["Parameter"] == "Nudge End"].iloc[0]
            target = summary.loc[summary["Parameter"] == "Target"].iloc[0]
            self.assertAlmostEqual(float(nudge_end["Azimuth"]), 35.0, places=4)
            self.assertAlmostEqual(float(nudge_end["Inc"]), 8.0, places=4)
            self.assertNotAlmostEqual(float(target["Azimuth"]), 35.0, places=1)
            self._assert_minimum_curvature_path(detailed)
            self._assert_plots(detailed, north, east, RKB - depth)

    def _assert_minimum_curvature_path(self, detailed):
        north = east = tvd = 0.0
        rows = detailed.reset_index(drop=True)
        for index in range(1, len(rows)):
            prev = rows.iloc[index - 1]
            row = rows.iloc[index]
            d_n, d_e, d_v = minimum_curvature_step(
                float(prev["Inc"]), float(prev["Azimuth"]),
                float(row["Inc"]), float(row["Azimuth"]),
                float(row["MD"]) - float(prev["MD"]),
            )
            north += d_n
            east += d_e
            tvd += d_v
            self.assertAlmostEqual(float(row["N+"]), north, delta=1e-4)
            self.assertAlmostEqual(float(row["E+"]), east, delta=1e-4)
            self.assertAlmostEqual(float(row["TVD"]), tvd, delta=1e-4)

    def _assert_plots(self, detailed, target_n, target_e, target_tvd):
        fig1 = plt.figure()
        ax1 = fig1.add_subplot(111)
        ax1.plot(detailed["Displacement"], detailed["TVD"])
        ax1.plot(math.hypot(target_n, target_e), target_tvd, "rx")
        x_padding = max(detailed["Displacement"]) * 0.1
        ax1.set_xlim(-100, max(detailed["Displacement"]) + x_padding)
        y_padding = max(detailed["TVD"]) * 0.1
        ax1.set_ylim(max(detailed["TVD"]) + y_padding, min(detailed["TVD"]) - y_padding)

        fig2 = plt.figure()
        ax2 = fig2.add_subplot(111)
        ax2.plot(detailed["E+"], detailed["N+"])
        ax2.plot(target_e, target_n, "rx")
        max_e = max(abs(max(detailed["E+"])), abs(min(detailed["E+"])), abs(target_e))
        max_n = max(abs(max(detailed["N+"])), abs(min(detailed["N+"])), abs(target_n))
        plot_range = max(max_e, max_n) * 1.2
        ax2.set_xlim(-plot_range, plot_range)
        ax2.set_ylim(-plot_range, plot_range)
        plt.close("all")

    def test_invalid_kop_and_bur_raise_clear_errors(self):
        with self.assertRaises(ValueError) as kop_error:
            APP.calculate_nudged_trajectory(
                SURFACE_N, SURFACE_E, RKB, TARGET_N, TARGET_E, TARGET_Z,
                500.0, 35.0, 30.0, 2.0,
                "KOP + Inclination",
                kop=500.0, target_inc=30.0, td_mode="nearest", custom_td=0.0,
            )
        self.assertIn("above the end of the nudge", str(kop_error.exception))

        with self.assertRaises(ValueError) as bur_error:
            APP.calculate_nudged_trajectory(
                SURFACE_N, SURFACE_E, RKB, TARGET_N, TARGET_E, TARGET_Z,
                200.0, 35.0, 8.0, 2.0,
                "KOP + BUR",
                kop=500.0, bur=0.05, td_mode="nearest", custom_td=0.0,
            )
        self.assertIn("too low", str(bur_error.exception).lower())

    def test_td_modes(self):
        north, east, depth = exact_nudge_target(
            200.0, 35.0, 8.0, 2.0,
            kop=600.0, final_inc=32.0, final_azi=200.0, bur=2.5, tangent_len=1500.0,
        )
        nearest, _, _, nearest_adjusted = self._run(
            "KOP + BUR", north, east, depth, kop=600.0, bur=2.5, td_mode="nearest",
        )
        target_md = float(nearest.loc[nearest["Parameter"] == "Target", "MD"].iloc[0])
        nearest_td = float(nearest.loc[nearest["Parameter"] == "TD", "MD"].iloc[0])
        self.assertGreater(nearest_td, target_md)
        self.assertEqual(nearest_td % 30.0, 0.0)
        self.assertFalse(nearest_adjusted)

        shallow, _, _, shallow_adjusted = self._run(
            "KOP + BUR", north, east, depth, kop=600.0, bur=2.5,
            td_mode="custom", custom_td=100.0,
        )
        shallow_td = float(shallow.loc[shallow["Parameter"] == "TD", "MD"].iloc[0])
        self.assertTrue(shallow_adjusted)
        self.assertAlmostEqual(shallow_td, nearest_td, places=4)

        deep, _, _, deep_adjusted = self._run(
            "KOP + BUR", north, east, depth, kop=600.0, bur=2.5,
            td_mode="custom", custom_td=4500.0,
        )
        self.assertFalse(deep_adjusted)
        self.assertAlmostEqual(float(deep.loc[deep["Parameter"] == "TD", "MD"].iloc[0]), 4500.0, places=4)


class SaveLoadAndExcelTest(unittest.TestCase):
    def _state(self, summary, detailed, distance, adjusted, enable_nudge=True):
        state = {
            "results_calculated": True,
            "summary_df": summary,
            "detailed_df": detailed,
            "distance_to_target": distance,
            "surface_northing": 0.0,
            "surface_easting": 0.0,
            "target_northing": 1.0,
            "target_easting": 2.0,
            "target_depth": -100.0,
            "rkb_elevation": RKB,
            "by_well": "Nudge Well",
            "by_field": "Field",
            "by_company": "Company",
            "design_version": "v1",
            "td_mode": "nearest",
            "custom_td": 0.0,
            "td_adjusted": adjusted,
            "enable_nudge": enable_nudge,
            "nudge_start_md": 200.0,
            "nudge_azimuth": 35.0,
            "nudge_inc": 8.0,
            "nudge_bur": 2.0,
        }
        return state

    def test_pickle_round_trip_and_old_files(self):
        north, east, depth = exact_nudge_target(
            200.0, 35.0, 8.0, 2.0,
            kop=600.0, final_inc=32.0, final_azi=200.0, bur=2.5, tangent_len=1500.0,
        )
        summary, detailed, distance, adjusted = APP.calculate_nudged_trajectory(
            0.0, 0.0, RKB, north, east, depth,
            200.0, 35.0, 8.0, 2.0,
            "KOP + BUR", kop=600.0, bur=2.5, td_mode="nearest", custom_td=0.0,
        )
        payload = APP.pack_design_work(self._state(summary, detailed, distance, adjusted))
        restored = APP.apply_saved_defaults(pickle.loads(pickle.dumps(payload)))
        self.assertTrue(restored["enable_nudge"])
        self.assertEqual(restored["nudge_start_md"], 200.0)
        self.assertEqual(restored["nudge_azimuth"], 35.0)
        self.assertEqual(restored["nudge_inc"], 8.0)
        self.assertEqual(restored["nudge_bur"], 2.0)
        pd.testing.assert_frame_equal(restored["summary_df"], summary)
        pd.testing.assert_frame_equal(restored["detailed_df"], detailed)

        legacy = {key: value for key, value in payload.items() if key not in APP.NUDGE_DEFAULTS}
        for key in APP.NUDGE_DEFAULTS:
            self.assertNotIn(key, legacy)
        legacy_restored = APP.apply_saved_defaults(legacy)
        self.assertFalse(legacy_restored["enable_nudge"])
        self.assertEqual(legacy_restored["nudge_start_md"], 200.0)
        self.assertEqual(legacy_restored["nudge_azimuth"], 35.0)
        self.assertEqual(legacy_restored["nudge_inc"], 8.0)
        self.assertEqual(legacy_restored["nudge_bur"], 2.0)
        self.assertEqual(legacy_restored["td_mode"], "nearest")
        pd.testing.assert_frame_equal(legacy_restored["summary_df"], summary)

    def test_excel_export(self):
        north, east, depth = exact_nudge_target(
            200.0, 35.0, 8.0, 2.0,
            kop=500.0, final_inc=30.0, final_azi=192.0, bur=1.2, tangent_len=1700.0,
        )
        summary, detailed, _, _ = APP.calculate_nudged_trajectory(
            0.0, 0.0, RKB, north, east, depth,
            200.0, 35.0, 8.0, 2.0,
            "KOP + Inclination", kop=500.0, target_inc=30.0, td_mode="nearest", custom_td=0.0,
        )
        for frame, sheet in ((summary, "Summary"), (detailed, "Detailed")):
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
                frame.to_excel(writer, index=False, sheet_name=sheet)
            buffer.seek(0)
            self.assertTrue(zipfile.is_zipfile(buffer))
            with zipfile.ZipFile(buffer) as workbook:
                names = workbook.namelist()
            self.assertTrue(any(name.startswith("xl/worksheets/") for name in names))


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False)
    sys.exit(0 if result.result.wasSuccessful() else 1)

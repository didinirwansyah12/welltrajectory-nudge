import streamlit as st
import pandas as pd
import numpy as np
import math
from math import sin, cos, tan, radians, degrees, sqrt, atan2, acos
import matplotlib.pyplot as plt
from datetime import datetime
import io
import pickle

# Helper functions
def calculate_dogleg_angle(inc1, inc2, azi1, azi2):
    """Calculate dogleg angle between two survey stations"""
    inc1_rad = radians(inc1)
    inc2_rad = radians(inc2)
    azi_diff_rad = radians(azi2 - azi1)
    
    dl_rad = acos(
        cos(inc1_rad) * cos(inc2_rad) + 
        sin(inc1_rad) * sin(inc2_rad) * cos(azi_diff_rad)
    )
    return degrees(dl_rad)

def minimum_curvature(inc1, inc2, azi1, azi2, md):
    """Minimum curvature calculations"""
    dl = radians(calculate_dogleg_angle(inc1, inc2, azi1, azi2))
    if dl < 0.0001:  # Straight section
        rf = 1.0
    else:
        rf = 2 / dl * tan(dl / 2)
    
    inc_avg = radians((inc1 + inc2) / 2)
    azi_avg = radians((azi1 + azi2) / 2)
    
    d_tvd = md * cos(inc_avg) * rf
    d_northing = md * sin(inc_avg) * cos(azi_avg) * rf
    d_easting = md * sin(inc_avg) * sin(azi_avg) * rf
    
    return d_tvd, d_northing, d_easting, rf

def calculate_trajectory(surface_northing, surface_easting, rkb_elevation, 
                         target_northing, target_easting, target_depth, 
                         kop, bur, target_inc=None, td_mode="nearest", custom_td=0.0):
    """Main trajectory calculation function"""
    # Calculate horizontal displacement and azimuth
    delta_n = target_northing - surface_northing
    delta_e = target_easting - surface_easting
    delta_h = sqrt(delta_n**2 + delta_e**2)
    azimuth = degrees(atan2(delta_e, delta_n)) % 360
    
    # Calculate radius of curvature
    bur_rad = bur * (np.pi/180) / 30  # Convert to rad/m
    radius = 1 / bur_rad
    
    # Initialize trajectory points
    points = []
    
    # 1. RKB Point (vertical, azimuth = 0)
    points.append({
        'Parameter': 'RKB',
        'MD': 0.0,
        'TVD': 0.0,
        'Inc': 0.0,
        'Azimuth': 0.0,  # Azimuth diset 0 untuk bagian vertikal
        'N+': 0.0,
        'E+': 0.0,
        'Northing': surface_northing,
        'Easting': surface_easting,
        'Displacement': 0.0,
        'TVDSS': rkb_elevation,
        'BUR': 0.0
    })
    
    # 2. KOP Point (vertical section, azimuth = 0)
    points.append({
        'Parameter': 'KOP',
        'MD': kop,
        'TVD': kop,
        'Inc': 0.0,
        'Azimuth': 0.0,  # Azimuth diset 0 untuk bagian vertikal
        'N+': 0.0,
        'E+': 0.0,
        'Northing': surface_northing,
        'Easting': surface_easting,
        'Displacement': 0.0,
        'TVDSS': rkb_elevation - kop,
        'BUR': 0.0
    })
    
    # Use provided inclination
    inc = target_inc
    
    # 3. Build section (KOP to EOB)
    build_length = radius * radians(inc)
    eob_md = kop + build_length
    
    # Calculate displacement at EOB
    hd_eob = radius * (1 - cos(radians(inc)))
    tvd_eob = kop + radius * sin(radians(inc))
    
    # Calculate northing and easting at EOB (relative to surface)
    n_eob = hd_eob * cos(radians(azimuth))
    e_eob = hd_eob * sin(radians(azimuth))
    
    points.append({
        'Parameter': 'EOB',
        'MD': eob_md,
        'TVD': tvd_eob,
        'Inc': inc,
        'Azimuth': azimuth,  # Azimuth mulai digunakan setelah KOP
        'N+': n_eob,
        'E+': e_eob,
        'Northing': surface_northing + n_eob,
        'Easting': surface_easting + e_eob,
        'Displacement': hd_eob,
        'TVDSS': rkb_elevation - tvd_eob,
        'BUR': bur
    })
    
    # 4. Tangent section (EOB to Target)
    delta_tvd_target = (rkb_elevation - target_depth) - tvd_eob
    tangent_length = delta_tvd_target / cos(radians(inc))
    
    hd_target = hd_eob + tangent_length * sin(radians(inc))
    target_md = eob_md + tangent_length
    
    # Calculate northing and easting at Target (relative to surface)
    n_target = hd_target * cos(radians(azimuth))
    e_target = hd_target * sin(radians(azimuth))
    
    points.append({
        'Parameter': 'Target',
        'MD': target_md,
        'TVD': rkb_elevation - target_depth,
        'Inc': inc,
        'Azimuth': azimuth,
        'N+': n_target,
        'E+': e_target,
        'Northing': surface_northing + n_target,
        'Easting': surface_easting + e_target,
        'Displacement': hd_target,
        'TVDSS': target_depth,
        'BUR': 0.0
    })
    
    # 5. TD (based on td_mode)
    td_adjusted = False
    if td_mode == "nearest":
        td_md = ((int(target_md) // 30) + 1) * 30
        if td_md <= target_md:
            td_md += 30
    else:  # custom
        if custom_td >= target_md:
            td_md = custom_td
        else:
            td_md = ((int(target_md) // 30) + 1) * 30
            if td_md <= target_md:
                td_md += 30
            td_adjusted = True
    
    delta_md_td = td_md - target_md
    delta_tvd_td = delta_md_td * cos(radians(inc))
    delta_hd_td = delta_md_td * sin(radians(inc))
    
    tvd_td = (rkb_elevation - target_depth) + delta_tvd_td
    hd_td = hd_target + delta_hd_td
    
    n_td = hd_td * cos(radians(azimuth))
    e_td = hd_td * sin(radians(azimuth))
    
    points.append({
        'Parameter': 'TD',
        'MD': td_md,
        'TVD': tvd_td,
        'Inc': inc,
        'Azimuth': azimuth,
        'N+': n_td,
        'E+': e_td,
        'Northing': surface_northing + n_td,
        'Easting': surface_easting + e_td,
        'Displacement': hd_td,
        'TVDSS': rkb_elevation - tvd_td,
        'BUR': 0.0
    })
    
    # Generate detailed survey at 30m intervals including KOP, EOB, Target, and TD
    detailed_survey = []
    
    # Create all possible MD points (30m intervals + key points)
    regular_intervals = list(np.arange(0, td_md + 30, 30))  # 30m intervals
    key_points = [0, kop, eob_md, target_md, td_md]  # Key points
    all_md_points = sorted(list(set(regular_intervals + key_points)))  # Combine and remove duplicates
    
    for md in all_md_points:
        if md > td_md:
            continue
            
        if md <= kop:  # Vertical section
            tvd = md
            inc = 0.0
            hd = 0.0
            n_rel = 0.0
            e_rel = 0.0
            bur_val = 0.0
            azi_val = 0.0  # Azimuth = 0 untuk bagian vertikal
            parameter = "RKB" if md == 0 else "KOP" if md == kop else "Vertical"
        elif md <= eob_md:  # Build section
            alpha = (md - kop) / radius
            inc = degrees(alpha)
            tvd = kop + radius * sin(alpha)
            hd = radius * (1 - cos(alpha))
            n_rel = hd * cos(radians(azimuth))
            e_rel = hd * sin(radians(azimuth))
            bur_val = bur
            azi_val = azimuth  # Azimuth mulai digunakan setelah KOP
            parameter = "EOB" if md == eob_md else "Build"
        else:  # Tangent section
            inc = target_inc
            delta_md = md - eob_md
            tvd = tvd_eob + delta_md * cos(radians(inc))
            hd = hd_eob + delta_md * sin(radians(inc))
            n_rel = hd * cos(radians(azimuth))
            e_rel = hd * sin(radians(azimuth))
            bur_val = 0.0
            azi_val = azimuth
            parameter = "Target" if md == target_md else ("TD" if md == td_md else "Tangent")
        
        detailed_survey.append({
            'MD': md,
            'TVD': tvd,
            'Inc': inc,
            'Azimuth': azi_val,  # Gunakan azi_val yang sudah ditentukan
            'N+': n_rel,
            'E+': e_rel,
            'Northing': surface_northing + n_rel,
            'Easting': surface_easting + e_rel,
            'Displacement': hd,
            'TVDSS': rkb_elevation - tvd,
            'BUR': bur_val,
            'Parameter': parameter
        })
    
    return pd.DataFrame(points), pd.DataFrame(detailed_survey), hd_target, delta_h, td_adjusted

# ----------------------------------------------------------------------
# Nudged design. Surface stays vertical to the nudge start, the nudge
# builds at a constant BUR along the nudge azimuth, the nudge attitude is
# held to the main-design KOP, and minimum curvature builds and turns
# from that attitude onto the target. calculate_trajectory above is the
# original constant-azimuth J-type path and is not used when nudging.
# ----------------------------------------------------------------------

def _deg(value):
    return math.radians(float(value))


def survey_minimum_curvature(survey_df, x0=0.0, y0=0.0, z0=0.0):
    """Calculate well trajectory using Minimum Curvature Method."""
    df = survey_df.copy()
    df = df.sort_values("MD").reset_index(drop=True)

    required = ["MD", "Inclination", "Azimuth"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing survey columns: {', '.join(missing)}")

    if df["MD"].duplicated().any():
        raise ValueError("Duplicate MD values found.")
    if (df["MD"].diff().dropna() <= 0).any():
        raise ValueError("MD must increase continuously.")
    if ((df["Inclination"] < 0) | (df["Inclination"] > 180)).any():
        raise ValueError("Inclination must be between 0 and 180 degrees.")
    if ((df["Azimuth"] < 0) | (df["Azimuth"] > 360)).any():
        raise ValueError("Azimuth must be between 0 and 360 degrees.")

    out = df.copy()
    out["X"] = float(x0)
    out["Y"] = float(y0)
    out["TVD"] = 0.0
    out["DLS"] = 0.0
    out["Z"] = float(z0)  # Z = surface elevation - TVD

    for i in range(1, len(out)):
        md1, md2 = out.loc[i-1, "MD"], out.loc[i, "MD"]
        inc1, inc2 = _deg(out.loc[i-1, "Inclination"]), _deg(out.loc[i, "Inclination"])
        azi1, azi2 = _deg(out.loc[i-1, "Azimuth"]), _deg(out.loc[i, "Azimuth"])
        dl = md2 - md1

        dogleg_angle = math.acos(max(-1.0, min(1.0,
            math.cos(inc2-inc1) -
            math.sin(inc1)*math.sin(inc2)*(1-math.cos(azi2-azi1))
        )))

        if abs(dogleg_angle) < 1e-12:
            rf = 1.0
        else:
            rf = 2.0 / dogleg_angle * math.tan(dogleg_angle / 2.0)

        d_tvd = (dl / 2.0) * (
            math.cos(inc1) + math.cos(inc2)
        ) * rf

        d_y = (dl / 2.0) * (
            math.sin(inc1)*math.cos(azi1) +
            math.sin(inc2)*math.cos(azi2)
        ) * rf

        d_x = (dl / 2.0) * (
            math.sin(inc1)*math.sin(azi1) +
            math.sin(inc2)*math.sin(azi2)
        ) * rf

        dls = math.degrees(dogleg_angle) / dl * 30.0 if dl else 0.0

        out.loc[i, "TVD"] = out.loc[i-1, "TVD"] + d_tvd
        out.loc[i, "X"] = out.loc[i-1, "X"] + d_x
        out.loc[i, "Y"] = out.loc[i-1, "Y"] + d_y
        out.loc[i, "DLS"] = dls
        out.loc[i, "Z"] = float(z0) - out.loc[i, "TVD"]

    return out


PHASE2_SUMMARY_COLUMNS = [
    "Parameter", "MD", "TVD", "Inc", "Azimuth",
    "N+", "E+", "Northing", "Easting",
    "Displacement", "TVDSS", "BUR",
]


def phase2_frame_from_calculated(calc_df, surface_easting, surface_northing):
    """Map a minimum-curvature result into the Phase 2 detailed-survey columns.

    Minimum curvature stores X as Easting and Y as Northing.
    """
    calc = calc_df.reset_index(drop=True)
    n_plus = calc["Y"].astype(float) - float(surface_northing)
    e_plus = calc["X"].astype(float) - float(surface_easting)
    bur = calc["DLS"].astype(float) if "DLS" in calc.columns else 0.0
    return pd.DataFrame({
        "MD": calc["MD"].astype(float),
        "TVD": calc["TVD"].astype(float),
        "Inclination": calc["Inclination"].astype(float),
        "Azimuth": calc["Azimuth"].astype(float),
        "N+": n_plus,
        "E+": e_plus,
        "Northing": calc["Y"].astype(float),
        "Easting": calc["X"].astype(float),
        "Displacement": np.hypot(n_plus.to_numpy(), e_plus.to_numpy()),
        "TVDSS": calc["Z"].astype(float),
        "BUR": bur,
        "Parameter": "Survey",
    })


def phase2_summary_from_frame(detailed, markers):
    """Build the Phase 2 summary table from labeled measured depths."""
    rows = []
    for label, md in markers:
        idx = (detailed["MD"] - float(md)).abs().idxmin()
        r = detailed.loc[idx]
        rows.append([
            label,
            float(r["MD"]), float(r["TVD"]), float(r["Inclination"]), float(r["Azimuth"]),
            float(r["N+"]), float(r["E+"]), float(r["Northing"]), float(r["Easting"]),
            float(r["Displacement"]), float(r["TVDSS"]), float(r["BUR"]),
        ])
    return pd.DataFrame(rows, columns=PHASE2_SUMMARY_COLUMNS)

_NUDGE_CLOSURE_M = 0.5


def _dogleg_rad_arrays(inc1, azi1, inc2, azi2):
    """Dogleg in radians. Angles are in radians. Inputs may be arrays."""
    val = (
        np.cos(inc1) * np.cos(inc2)
        + np.sin(inc1) * np.sin(inc2) * np.cos(azi2 - azi1)
    )
    return np.arccos(np.clip(val, -1.0, 1.0))


def _arc_displacement(inc1, azi1, inc2, azi2, length):
    """North, East and TVD change along one minimum-curvature arc.

    Angles are radians. ``length`` is measured depth along the arc.
    """
    phi = _dogleg_rad_arrays(inc1, azi1, inc2, azi2)
    tiny = np.abs(phi) < 1e-10
    rf = np.ones_like(phi, dtype=float)
    rf = np.where(tiny, 1.0, (2.0 / np.where(tiny, 1.0, phi)) * np.tan(np.where(tiny, 0.0, phi) / 2.0))
    # A zero-length or zero-dogleg step follows the starting attitude.
    straight_n = length * np.sin(inc1) * np.cos(azi1)
    straight_e = length * np.sin(inc1) * np.sin(azi1)
    straight_v = length * np.cos(inc1)
    d_n = (length / 2.0) * (np.sin(inc1) * np.cos(azi1) + np.sin(inc2) * np.cos(azi2)) * rf
    d_e = (length / 2.0) * (np.sin(inc1) * np.sin(azi1) + np.sin(inc2) * np.sin(azi2)) * rf
    d_v = (length / 2.0) * (np.cos(inc1) + np.cos(inc2)) * rf
    use_straight = tiny | (np.abs(length) < 1e-12)
    return (
        np.where(use_straight, straight_n, d_n),
        np.where(use_straight, straight_e, d_e),
        np.where(use_straight, straight_v, d_v),
    )


def _attitude_along_arc(inc1, azi1, inc2, azi2, fraction):
    """Inclination and azimuth, in degrees, at a fraction of a constant-curvature arc."""
    i1, a1 = math.radians(inc1), math.radians(azi1)
    i2, a2 = math.radians(inc2), math.radians(azi2)
    t1 = np.array([math.sin(i1) * math.cos(a1), math.sin(i1) * math.sin(a1), math.cos(i1)])
    t2 = np.array([math.sin(i2) * math.cos(a2), math.sin(i2) * math.sin(a2), math.cos(i2)])
    phi = float(_dogleg_rad_arrays(i1, a1, i2, a2))
    s = min(1.0, max(0.0, float(fraction)))
    if phi < 1e-10:
        tangent = t1
    else:
        tangent = (math.sin((1.0 - s) * phi) * t1 + math.sin(s * phi) * t2) / math.sin(phi)
    norm = float(np.linalg.norm(tangent))
    if norm < 1e-12:
        tangent = t1
    else:
        tangent = tangent / norm
    inc = math.degrees(math.acos(min(1.0, max(-1.0, float(tangent[2])))))
    azi = math.degrees(math.atan2(float(tangent[1]), float(tangent[0]))) % 360.0
    return inc, azi


def _nudge_section(start_md, nudge_inc_deg, nudge_azi_deg, nudge_bur):
    """Vertical hole to ``start_md``, then a build to the nudge inclination."""
    if start_md < -1e-6:
        raise ValueError("Nudge start depth must be 0 m or deeper.")
    if not 0.0 < float(nudge_inc_deg) < 90.0:
        raise ValueError("Nudge inclination must be between 0 and 90 degrees.")
    if float(nudge_bur) <= 0:
        raise ValueError("Nudge BUR must be greater than 0 deg/30 m.")
    radius = 30.0 / math.radians(float(nudge_bur))
    inc = math.radians(float(nudge_inc_deg))
    build_md = radius * inc
    end_md = float(start_md) + build_md
    tvd_end = float(start_md) + radius * math.sin(inc)
    hd_end = radius * (1.0 - math.cos(inc))
    azi = math.radians(float(nudge_azi_deg) % 360.0)
    return {
        "start_md": float(start_md),
        "end_md": end_md,
        "inc_deg": float(nudge_inc_deg),
        "azi_deg": float(nudge_azi_deg) % 360.0,
        "bur": float(nudge_bur),
        "radius": radius,
        "tvd_end": tvd_end,
        "hd_end": hd_end,
        "north_end": hd_end * math.cos(azi),
        "east_end": hd_end * math.sin(azi),
    }


def _hold_to_kop(nudge, kop):
    """Hold the nudge attitude from the end of the nudge down to KOP."""
    if float(kop) < nudge["end_md"] - 0.01:
        raise ValueError(
            f"KOP ({float(kop):.2f} m) is above the end of the nudge "
            f"({nudge['end_md']:.2f} m MD). The main-design KOP must be below the nudge."
        )
    kop = max(float(kop), nudge["end_md"])
    dmd = kop - nudge["end_md"]
    inc = math.radians(nudge["inc_deg"])
    azi = math.radians(nudge["azi_deg"])
    tvd = nudge["tvd_end"] + dmd * math.cos(inc)
    hd = nudge["hd_end"] + dmd * math.sin(inc)
    return {
        "kop": kop,
        "tvd": tvd,
        "north": hd * math.cos(azi),
        "east": hd * math.sin(azi),
        "inc": nudge["inc_deg"],
        "azi": nudge["azi_deg"],
    }


def _closure_residual(inc0, azi0, inc_f, azi_f, length, tangent_length, delta):
    d_n, d_e, d_v = _arc_displacement(
        math.radians(inc0), math.radians(azi0),
        math.radians(inc_f), math.radians(azi_f),
        float(length),
    )
    i_f = math.radians(inc_f)
    a_f = math.radians(azi_f)
    pred = np.array([
        float(d_n) + tangent_length * math.sin(i_f) * math.cos(a_f),
        float(d_e) + tangent_length * math.sin(i_f) * math.sin(a_f),
        float(d_v) + tangent_length * math.cos(i_f),
    ], dtype=float)
    miss = pred - np.asarray(delta, dtype=float)
    return float(np.linalg.norm(miss)), pred


def _best_curve_tangent(inc0, azi0, delta, inc_f, azi_f, bur):
    """Closure of one minimum-curvature curve at a fixed BUR, plus its tangent."""
    phi = float(_dogleg_rad_arrays(
        math.radians(inc0), math.radians(azi0),
        math.radians(inc_f), math.radians(azi_f),
    ))
    dls = math.radians(float(bur)) / 30.0
    curve_len = 0.0 if phi < 1e-10 else phi / dls
    d_n, d_e, d_v = _arc_displacement(
        math.radians(inc0), math.radians(azi0),
        math.radians(inc_f), math.radians(azi_f),
        curve_len,
    )
    remain = np.asarray(delta, dtype=float) - np.array([float(d_n), float(d_e), float(d_v)])
    tangent = np.array([
        math.sin(math.radians(inc_f)) * math.cos(math.radians(azi_f)),
        math.sin(math.radians(inc_f)) * math.sin(math.radians(azi_f)),
        math.cos(math.radians(inc_f)),
    ])
    tangent_len = float(np.dot(remain, tangent))
    if tangent_len < -1e-3:
        return None
    miss = float(np.linalg.norm(remain - tangent_len * tangent))
    return miss, float(inc_f), float(azi_f) % 360.0, curve_len, tangent_len


def _refine_fixed_bur(inc0, azi0, delta, inc_f, azi_f, bur, inc_fixed=False):
    """Tighten inclination and azimuth around a seed. Inclination stays fixed when requested."""
    best = _best_curve_tangent(inc0, azi0, delta, inc_f, azi_f, bur)
    if best is None:
        best = (1e9, inc_f, azi_f, 0.0, 0.0)
    for scale in (1.0, 0.2, 0.05):
        inc_vals = [inc_f] if inc_fixed else np.linspace(best[1] - scale, best[1] + scale, 9)
        azi_vals = np.linspace(best[2] - 2.0 * scale, best[2] + 2.0 * scale, 17)
        for inc_try in inc_vals:
            if not 0.2 < float(inc_try) < 89.8:
                continue
            for azi_try in azi_vals:
                item = _best_curve_tangent(inc0, azi0, delta, float(inc_try), float(azi_try) % 360.0, bur)
                if item is not None and item[0] < best[0]:
                    best = item
    return best


def _solve_curve_and_tangent(inc0, azi0, delta, final_inc=None, bur=None):
    """Find the build/turn and tangent that land on ``delta`` (north, east, TVD).

    Supply ``final_inc`` to solve BUR, or ``bur`` to solve the final inclination.
    Returns final inc, final azimuth, curve length, tangent length, BUR and closure.
    """
    delta = np.asarray(delta, dtype=float)
    if final_inc is not None and bur is None:
        inc_f = float(final_inc)
        i0 = math.radians(inc0)
        a0 = math.radians(azi0)
        i_f = math.radians(inc_f)
        best = None
        for azi in np.linspace(0.0, 360.0, 721, endpoint=False):
            a_f = math.radians(float(azi))
            phi = float(_dogleg_rad_arrays(i0, a0, i_f, a_f))
            rf = 1.0 if phi < 1e-10 else (2.0 / phi) * math.tan(phi / 2.0)
            matrix = np.array([
                [0.5 * (math.sin(i0) * math.cos(a0) + math.sin(i_f) * math.cos(a_f)) * rf,
                 math.sin(i_f) * math.cos(a_f)],
                [0.5 * (math.sin(i0) * math.sin(a0) + math.sin(i_f) * math.sin(a_f)) * rf,
                 math.sin(i_f) * math.sin(a_f)],
                [0.5 * (math.cos(i0) + math.cos(i_f)) * rf, math.cos(i_f)],
            ], dtype=float)
            sol, _, _, _ = np.linalg.lstsq(matrix, delta, rcond=None)
            curve_len = float(sol[0])
            tangent_len = float(sol[1])
            if curve_len < -1e-3 or tangent_len < -1e-3:
                continue
            curve_len = max(0.0, curve_len)
            tangent_len = max(0.0, tangent_len)
            miss, _ = _closure_residual(inc0, azi0, inc_f, float(azi), curve_len, tangent_len, delta)
            phi_deg = math.degrees(phi)
            solved_bur = 0.0 if curve_len < 1e-4 else phi_deg / curve_len * 30.0
            item = (miss, inc_f, float(azi) % 360.0, curve_len, tangent_len, solved_bur)
            if best is None or item[0] < best[0]:
                best = item
        if best is None:
            raise ValueError(
                "The target cannot be reached from the nudge at this inclination. "
                "Lower the nudge inclination or move the KOP."
            )
        seed_azi = best[2]
        for azi in np.linspace(seed_azi - 0.6, seed_azi + 0.6, 121):
            a_f = math.radians(float(azi) % 360.0)
            phi = float(_dogleg_rad_arrays(i0, a0, i_f, a_f))
            rf = 1.0 if phi < 1e-10 else (2.0 / phi) * math.tan(phi / 2.0)
            matrix = np.array([
                [0.5 * (math.sin(i0) * math.cos(a0) + math.sin(i_f) * math.cos(a_f)) * rf,
                 math.sin(i_f) * math.cos(a_f)],
                [0.5 * (math.sin(i0) * math.sin(a0) + math.sin(i_f) * math.sin(a_f)) * rf,
                 math.sin(i_f) * math.sin(a_f)],
                [0.5 * (math.cos(i0) + math.cos(i_f)) * rf, math.cos(i_f)],
            ], dtype=float)
            sol, _, _, _ = np.linalg.lstsq(matrix, delta, rcond=None)
            curve_len = max(0.0, float(sol[0]))
            tangent_len = max(0.0, float(sol[1]))
            if float(sol[0]) < -1e-3 or float(sol[1]) < -1e-3:
                continue
            miss, _ = _closure_residual(inc0, azi0, inc_f, float(azi) % 360.0, curve_len, tangent_len, delta)
            phi_deg = math.degrees(phi)
            solved_bur = 0.0 if curve_len < 1e-4 else phi_deg / curve_len * 30.0
            item = (miss, inc_f, float(azi) % 360.0, curve_len, tangent_len, solved_bur)
            if item[0] < best[0]:
                best = item
        miss, inc_f, azi_f, curve_len, tangent_len, solved_bur = best
    elif bur is not None and final_inc is None:
        incs = np.linspace(0.5, 89.0, 178)
        azis = np.linspace(0.0, 360.0, 360, endpoint=False)
        best = None
        for inc_f in incs:
            for azi in azis[::2]:
                item = _best_curve_tangent(inc0, azi0, delta, float(inc_f), float(azi), bur)
                if item is not None and (best is None or item[0] < best[0]):
                    best = item
        if best is None:
            raise ValueError(
                f"BUR {float(bur):.2f} deg/30 m cannot build a path from the nudge to the target. "
                "Increase the BUR."
            )
        best = _refine_fixed_bur(inc0, azi0, delta, best[1], best[2], bur, inc_fixed=False)
        miss, inc_f, azi_f, curve_len, tangent_len = best
        solved_bur = float(bur)
    else:
        raise ValueError("The main design must fix either the final inclination or the BUR.")

    if bur is None:
        polished = _polish_free_bur_azimuth(inc0, azi0, delta, inc_f, azi_f)
        if polished is not None and polished[0] < miss:
            miss, inc_f, azi_f, curve_len, tangent_len, solved_bur = polished
    else:
        polished = _polish_fixed_bur_attitude(inc0, azi0, delta, inc_f, azi_f, float(bur))
        if polished is not None and polished[0] < miss:
            miss, inc_f, azi_f, curve_len, tangent_len = polished
            solved_bur = float(bur)

    if miss > _NUDGE_CLOSURE_M:
        if bur is not None:
            raise ValueError(
                f"BUR {float(bur):.2f} deg/30 m is too low to reach the target from the nudge. "
                "Increase the BUR, or move the nudge so the main design has room to build and turn. "
                f"The closest approach is {miss:.2f} m."
            )
        raise ValueError(
            "The target cannot be reached with these values. "
            "The KOP has to be below the end of the nudge, and the build has to be able to turn "
            f"from the nudge ({inc0:.2f}° inclination, {azi0:.2f}° azimuth) onto the target. "
            f"The closest approach is {miss:.2f} m."
        )
    return {
        "inc": float(inc_f),
        "azimuth": float(azi_f) % 360.0,
        "curve_length": float(curve_len),
        "tangent_length": float(tangent_len),
        "bur": float(solved_bur),
        "closure_m": float(miss),
    }


def _solve_kop_inc_bur(nudge, target_north, target_east, target_tvd, target_inc, bur):
    """Solve KOP for a fixed final inclination and BUR. KOP stays below the nudge."""
    inc = math.radians(nudge["inc_deg"])
    if abs(math.cos(inc)) < 1e-4:
        raise ValueError("The nudge inclination is too close to horizontal to hold down to a KOP.")
    max_hold = max(0.0, (target_tvd - nudge["tvd_end"]) / math.cos(inc))
    kop_hi = nudge["end_md"] + max_hold
    if kop_hi < nudge["end_md"] + 1.0:
        raise ValueError(
            f"The nudge already reaches TVD {nudge['tvd_end']:.2f} m, at or below the target TVD "
            f"{target_tvd:.2f} m. Reduce the nudge start depth, inclination or BUR."
        )
    best = None
    for kop in np.linspace(nudge["end_md"], kop_hi, 120):
        held = _hold_to_kop(nudge, float(kop))
        if held["tvd"] > target_tvd + 0.5:
            continue
        delta = np.array([
            target_north - held["north"],
            target_east - held["east"],
            target_tvd - held["tvd"],
        ])
        for azi in np.linspace(0.0, 360.0, 360, endpoint=False):
            item = _best_curve_tangent(
                nudge["inc_deg"], nudge["azi_deg"], delta, float(target_inc), float(azi), bur
            )
            if item is None:
                continue
            packed = (item[0], float(kop), item[2], item[3], item[4])
            if best is None or packed[0] < best[0]:
                best = packed
    if best is None:
        raise ValueError(
            f"BUR {float(bur):.2f} deg/30 m is too low, or the nudge ends too deep, "
            "to reach the target with a KOP below the nudge."
        )
    miss, kop, azi, curve_len, tangent_len = best
    for kop_try in np.linspace(kop - 25.0, kop + 25.0, 26):
        if kop_try < nudge["end_md"] - 1e-6:
            continue
        held = _hold_to_kop(nudge, float(kop_try))
        delta = np.array([
            target_north - held["north"],
            target_east - held["east"],
            target_tvd - held["tvd"],
        ])
        refined = _refine_fixed_bur(
            nudge["inc_deg"], nudge["azi_deg"], delta, float(target_inc), azi, bur, inc_fixed=True
        )
        if refined[0] < miss:
            miss, _, azi, curve_len, tangent_len = refined
            kop = float(kop_try)
    polished = _polish_kop_azimuth(
        nudge, target_north, target_east, target_tvd, float(target_inc), float(bur), kop, azi
    )
    if polished is not None and polished[0] < miss:
        miss, kop, azi, curve_len, tangent_len = polished

    if miss > _NUDGE_CLOSURE_M:
        raise ValueError(
            f"BUR {float(bur):.2f} deg/30 m is too low, or the nudge ends too deep, "
            "to reach the target with a KOP below the nudge. "
            f"The closest approach is {miss:.2f} m."
        )
    return {
        "kop": float(kop),
        "inc": float(target_inc),
        "azimuth": float(azi) % 360.0,
        "curve_length": float(curve_len),
        "tangent_length": float(tangent_len),
        "bur": float(bur),
        "closure_m": float(miss),
    }


def plan_nudged_design(
    surface_n, surface_e, rkb,
    target_n, target_e, target_tvdss,
    nudge_start_md, nudge_azimuth, nudge_inc, nudge_bur,
    method, kop=None, target_inc=None, bur=None,
    td_mode="Automatic", custom_td=None, station_interval=30.0,
):
    """Build a vertical hole, a nudge, then the main design on to the target.

    ``method`` is ``KOP + Inclination``, ``KOP + BUR`` or ``Inclination + BUR``.
    The main curve uses minimum curvature from the nudge attitude to the
    attitude that reaches the target. Returns the Phase 2 detailed frame,
    summary, info and the solved design values.
    """
    target_tvd = float(rkb) - float(target_tvdss)
    if target_tvd <= 0:
        raise ValueError("Target TVD must be below the RKB.")
    nudge = _nudge_section(nudge_start_md, nudge_inc, nudge_azimuth, nudge_bur)
    if nudge["tvd_end"] > target_tvd + 0.5:
        raise ValueError(
            f"The nudge reaches TVD {nudge['tvd_end']:.2f} m before the target TVD "
            f"{target_tvd:.2f} m. Reduce the nudge start depth, inclination or BUR."
        )

    rel_n = float(target_n) - float(surface_n)
    rel_e = float(target_e) - float(surface_e)

    if method == "KOP + Inclination":
        if kop is None or target_inc is None:
            raise ValueError("KOP and target inclination are required for this design method.")
        held = _hold_to_kop(nudge, kop)
        if held["tvd"] > target_tvd + 0.5:
            raise ValueError(
                f"KOP {held['kop']:.2f} m is too deep: holding the nudge reaches TVD "
                f"{held['tvd']:.2f} m before the target TVD {target_tvd:.2f} m."
            )
        solved = _solve_curve_and_tangent(
            nudge["inc_deg"], nudge["azi_deg"],
            np.array([rel_n - held["north"], rel_e - held["east"], target_tvd - held["tvd"]]),
            final_inc=float(target_inc),
        )
        solved["kop"] = held["kop"]
    elif method == "KOP + BUR":
        if kop is None or bur is None:
            raise ValueError("KOP and BUR are required for this design method.")
        if float(bur) <= 0:
            raise ValueError("BUR must be greater than 0 deg/30 m.")
        held = _hold_to_kop(nudge, kop)
        if held["tvd"] > target_tvd + 0.5:
            raise ValueError(
                f"KOP {held['kop']:.2f} m is too deep: holding the nudge reaches TVD "
                f"{held['tvd']:.2f} m before the target TVD {target_tvd:.2f} m."
            )
        solved = _solve_curve_and_tangent(
            nudge["inc_deg"], nudge["azi_deg"],
            np.array([rel_n - held["north"], rel_e - held["east"], target_tvd - held["tvd"]]),
            bur=float(bur),
        )
        solved["kop"] = held["kop"]
    elif method == "Inclination + BUR":
        if target_inc is None or bur is None:
            raise ValueError("Target inclination and BUR are required for this design method.")
        if float(bur) <= 0:
            raise ValueError("BUR must be greater than 0 deg/30 m.")
        solved = _solve_kop_inc_bur(
            nudge, rel_n, rel_e, target_tvd, float(target_inc), float(bur)
        )
    else:
        raise ValueError(f"Unknown design method: {method}")

    kop = float(solved["kop"])
    curve_len = float(solved["curve_length"])
    tangent_len = float(solved["tangent_length"])
    eob = kop + curve_len
    target_md = eob + tangent_len
    td, td_adjusted = _app_standdown_td(target_md, td_mode, custom_td)

    keys = [0.0, nudge["start_md"], nudge["end_md"], kop, eob, target_md, td]
    regular = list(np.arange(0.0, td + station_interval * 0.01, station_interval))
    mds = sorted({
        round(float(md), 6)
        for md in regular + keys
        if -1e-8 <= float(md) <= td + 1e-6
    })
    rows = []
    for md in mds:
        if md <= nudge["start_md"] + 1e-8:
            inc, azi, section = 0.0, 0.0, "Vertical"
        elif md <= nudge["end_md"] + 1e-8:
            theta = (md - nudge["start_md"]) / nudge["radius"]
            inc, azi, section = math.degrees(theta), nudge["azi_deg"], "Nudge"
        elif md <= kop + 1e-8:
            inc, azi, section = nudge["inc_deg"], nudge["azi_deg"], "Hold"
        elif md <= eob + 1e-8 and curve_len > 1e-6:
            inc, azi = _attitude_along_arc(
                nudge["inc_deg"], nudge["azi_deg"],
                solved["inc"], solved["azimuth"],
                (md - kop) / curve_len,
            )
            section = "Build"
        else:
            inc, azi, section = solved["inc"], solved["azimuth"], "Tangent"
        rows.append({"MD": md, "Inclination": inc, "Azimuth": azi, "Section": section})
    survey = pd.DataFrame(rows)
    calc = survey_minimum_curvature(survey[["MD", "Inclination", "Azimuth"]], surface_e, surface_n, rkb)
    detailed = phase2_frame_from_calculated(calc, surface_e, surface_n)
    detailed["Parameter"] = [
        _station_parameter(float(md), str(section), nudge, kop, eob, target_md, td)
        for md, section in zip(survey["MD"].tolist(), survey["Section"].tolist())
    ]

    markers = [
        ("RKB", 0.0),
        ("Nudge Start", nudge["start_md"]),
        ("Nudge End", nudge["end_md"]),
        ("KOP", kop),
        ("EOB", eob),
        ("Target", target_md),
        ("TD", td),
    ]
    summary = phase2_summary_from_frame(detailed, markers)
    info = {
        "source": "Nudged design",
        "nudge_start_md": nudge["start_md"],
        "nudge_end_md": nudge["end_md"],
        "nudge_inc": nudge["inc_deg"],
        "nudge_azimuth": nudge["azi_deg"],
        "nudge_bur": nudge["bur"],
        "kop": kop,
        "eob": eob,
        "target_md": target_md,
        "td": td,
        "target_inc": solved["inc"],
        "bur": solved["bur"],
        "final_azimuth": solved["azimuth"],
        "closure_m": solved["closure_m"],
        "td_adjusted": td_adjusted,
        "target_tvd": target_tvd,
        "rkb_elevation": float(rkb),
        "target_depth_masl": float(target_tvdss),
    }
    return {
        "survey": survey[["MD", "Inclination", "Azimuth"]].copy(),
        "detailed": detailed,
        "summary": summary,
        "info": info,
        "solved": solved,
        "surface": (float(surface_e), float(surface_n), float(rkb)),
    }


# Nudge defaults saved with a design and restored from older files that omit them.
NUDGE_DEFAULTS = {
    "enable_nudge": False,
    "nudge_start_md": 200.0,
    "nudge_azimuth": 35.0,
    "nudge_inc": 8.0,
    "nudge_bur": 2.0,
}


def _lengths_for_fixed_attitudes(inc0, azi0, inc_f, azi_f, delta):
    """Curve and tangent lengths that close ``delta`` for one end attitude.

    Returns ``(miss, curve_len, tangent_len, solved_bur)`` or None when either
    length would run backwards.
    """
    azi_f = float(azi_f) % 360.0
    i0 = math.radians(inc0)
    a0 = math.radians(azi0)
    i_f = math.radians(inc_f)
    a_f = math.radians(azi_f)
    phi = float(_dogleg_rad_arrays(i0, a0, i_f, a_f))
    rf = 1.0 if phi < 1e-10 else (2.0 / phi) * math.tan(phi / 2.0)
    matrix = np.array([
        [0.5 * (math.sin(i0) * math.cos(a0) + math.sin(i_f) * math.cos(a_f)) * rf,
         math.sin(i_f) * math.cos(a_f)],
        [0.5 * (math.sin(i0) * math.sin(a0) + math.sin(i_f) * math.sin(a_f)) * rf,
         math.sin(i_f) * math.sin(a_f)],
        [0.5 * (math.cos(i0) + math.cos(i_f)) * rf, math.cos(i_f)],
    ], dtype=float)
    sol, _, _, _ = np.linalg.lstsq(matrix, np.asarray(delta, dtype=float), rcond=None)
    curve_len = float(sol[0])
    tangent_len = float(sol[1])
    if curve_len < -1e-3 or tangent_len < -1e-3:
        return None
    curve_len = max(0.0, curve_len)
    tangent_len = max(0.0, tangent_len)
    miss, _ = _closure_residual(inc0, azi0, float(inc_f), azi_f, curve_len, tangent_len, delta)
    phi_deg = math.degrees(phi)
    solved_bur = 0.0 if curve_len < 1e-4 else phi_deg / curve_len * 30.0
    return miss, curve_len, tangent_len, solved_bur


def _polish_free_bur_azimuth(inc0, azi0, delta, inc_f, seed_azi):
    """Tighten azimuth for a fixed final inclination. Lengths are solved exactly."""
    def evaluate(azi):
        solved = _lengths_for_fixed_attitudes(inc0, azi0, inc_f, azi, delta)
        if solved is None:
            return None
        miss, curve_len, tangent_len, solved_bur = solved
        return (miss, float(inc_f), float(azi) % 360.0, curve_len, tangent_len, solved_bur)

    azi = float(seed_azi) % 360.0
    best = evaluate(azi)
    step = 0.25
    for _ in range(48):
        improved = False
        for delta_azi in (step, -step):
            item = evaluate(azi + delta_azi)
            if item is not None and (best is None or item[0] < best[0] - 1e-12):
                best = item
                azi = item[2]
                improved = True
                break
        if not improved:
            step *= 0.5
            if step < 1e-7:
                break
    return best


def _polish_fixed_bur_attitude(inc0, azi0, delta, inc_f, azi_f, bur):
    """Tighten inclination and azimuth around a fixed-BUR seed."""
    def evaluate(inc, azi):
        if not 0.2 < float(inc) < 89.8:
            return None
        return _best_curve_tangent(inc0, azi0, delta, float(inc), float(azi) % 360.0, bur)

    inc = float(inc_f)
    azi = float(azi_f) % 360.0
    best = evaluate(inc, azi)
    step_inc, step_azi = 0.4, 0.4
    neighbors = (
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (1, -1), (-1, 1), (-1, -1),
    )
    for _ in range(60):
        improved = False
        for sign_inc, sign_azi in neighbors:
            item = evaluate(inc + sign_inc * step_inc, azi + sign_azi * step_azi)
            if item is not None and (best is None or item[0] < best[0] - 1e-12):
                best = item
                inc, azi = item[1], item[2]
                improved = True
                break
        if not improved:
            step_inc *= 0.5
            step_azi *= 0.5
            if step_inc < 1e-5 and step_azi < 1e-5:
                break
    return best


def _polish_kop_azimuth(nudge, target_north, target_east, target_tvd, target_inc, bur, kop, azi):
    """Tighten KOP and final azimuth for a fixed inclination and BUR."""
    def evaluate(kop_try, azi_try):
        if float(kop_try) < nudge["end_md"] - 1e-6:
            return None
        try:
            held = _hold_to_kop(nudge, float(kop_try))
        except ValueError:
            return None
        if held["tvd"] > target_tvd + 0.5:
            return None
        delta = np.array([
            target_north - held["north"],
            target_east - held["east"],
            target_tvd - held["tvd"],
        ])
        item = _best_curve_tangent(
            nudge["inc_deg"], nudge["azi_deg"], delta,
            float(target_inc), float(azi_try) % 360.0, bur,
        )
        if item is None:
            return None
        return (item[0], float(kop_try), item[2], item[3], item[4])

    kop = float(kop)
    azi = float(azi) % 360.0
    best = evaluate(kop, azi)
    step_kop, step_azi = 4.0, 0.3
    neighbors = (
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (1, -1), (-1, 1), (-1, -1),
    )
    for _ in range(60):
        improved = False
        for sign_kop, sign_azi in neighbors:
            item = evaluate(kop + sign_kop * step_kop, azi + sign_azi * step_azi)
            if item is not None and (best is None or item[0] < best[0] - 1e-12):
                best = item
                kop, azi = item[1], item[2]
                improved = True
                break
        if not improved:
            step_kop *= 0.5
            step_azi *= 0.5
            if step_kop < 1e-4 and step_azi < 1e-6:
                break
    return best


def _station_parameter(md, section, nudge, kop, eob, target_md, td):
    """Name a survey station, keeping key depths visible in the detailed table."""
    tol = 1e-4
    if abs(md - td) <= tol:
        return "TD"
    if abs(md - target_md) <= tol:
        return "Target"
    if abs(md - eob) <= tol and abs(eob - kop) > tol:
        return "EOB"
    if abs(md - kop) <= tol:
        return "KOP"
    if abs(md - float(nudge["end_md"])) <= tol and abs(float(nudge["end_md"]) - kop) > tol:
        return "Nudge End"
    if abs(md - float(nudge["start_md"])) <= tol and md > tol:
        return "Nudge Start"
    if abs(md) <= tol:
        return "RKB"
    return section


def _app_standdown_td(target_md, td_mode, custom_td):
    """Match the existing J-type TD rule: next 30 m standdown, or a deeper custom TD."""
    def standdown(md):
        td_md = ((int(md) // 30) + 1) * 30
        if td_md <= md:
            td_md += 30
        return float(td_md)

    mode = str(td_mode).strip().lower()
    if mode in ("nearest", "automatic"):
        return standdown(target_md), False
    if custom_td is not None and float(custom_td) >= float(target_md):
        return float(custom_td), False
    return standdown(target_md), True


def calculate_nudged_trajectory(
    surface_northing, surface_easting, rkb_elevation,
    target_northing, target_easting, target_depth,
    nudge_start_md, nudge_azimuth, nudge_inc, nudge_bur,
    method, kop=None, bur=None, target_inc=None,
    td_mode="nearest", custom_td=0.0,
):
    """Vertical hole, nudge, hold to KOP, then minimum-curvature build and turn.

    ``method`` is ``KOP + Inclination``, ``KOP + BUR`` or ``Inclination + BUR``.
    Returns the summary table, detailed survey, 3D distance to the target and
    whether a shallow custom TD was replaced by the standdown depth.
    """
    planned = plan_nudged_design(
        surface_northing, surface_easting, rkb_elevation,
        target_northing, target_easting, target_depth,
        nudge_start_md, nudge_azimuth, nudge_inc, nudge_bur,
        method,
        kop=kop,
        target_inc=target_inc,
        bur=bur,
        td_mode=td_mode,
        custom_td=custom_td,
    )
    summary = planned["summary"][PHASE2_SUMMARY_COLUMNS].copy()
    detailed = planned["detailed"].rename(columns={"Inclination": "Inc"})
    detailed = detailed[[
        "MD", "TVD", "Inc", "Azimuth", "N+", "E+",
        "Northing", "Easting", "Displacement", "TVDSS", "BUR", "Parameter",
    ]].copy()
    target_rows = detailed[detailed["Parameter"] == "Target"]
    if target_rows.empty:
        target_md = planned["info"]["target_md"]
        target_rows = detailed.loc[[(detailed["MD"] - target_md).abs().idxmin()]]
    row = target_rows.iloc[0]
    distance = math.sqrt(
        (float(row["Northing"]) - float(target_northing)) ** 2
        + (float(row["Easting"]) - float(target_easting)) ** 2
        + (float(row["TVDSS"]) - float(target_depth)) ** 2
    )
    return summary, detailed, float(distance), bool(planned["info"]["td_adjusted"])


def apply_saved_defaults(saved_data):
    """Fill TD and nudge keys so older pickle files still load."""
    saved_data = dict(saved_data)
    if "td_mode" not in saved_data:
        saved_data["td_mode"] = "nearest"
    if "custom_td" not in saved_data:
        saved_data["custom_td"] = 0.0
    if "td_adjusted" not in saved_data:
        saved_data["td_adjusted"] = False
    for key, default in NUDGE_DEFAULTS.items():
        if key not in saved_data:
            saved_data[key] = default
    return saved_data


def pack_design_work(session):
    """Pickle payload for Download Design Work, including nudge inputs."""
    getter = session.get
    payload = {
        "results_calculated": getter("results_calculated"),
        "summary_df": getter("summary_df"),
        "detailed_df": getter("detailed_df"),
        "distance_to_target": getter("distance_to_target"),
        "surface_northing": getter("surface_northing"),
        "surface_easting": getter("surface_easting"),
        "target_northing": getter("target_northing"),
        "target_easting": getter("target_easting"),
        "target_depth": getter("target_depth"),
        "rkb_elevation": getter("rkb_elevation"),
        "by_well": getter("by_well"),
        "by_field": getter("by_field"),
        "by_company": getter("by_company"),
        "design_version": getter("design_version"),
        "td_mode": getter("td_mode"),
        "custom_td": getter("custom_td"),
        "td_adjusted": getter("td_adjusted"),
    }
    for key, default in NUDGE_DEFAULTS.items():
        payload[key] = getter(key, default)
    return payload

# Streamlit UI Configuration
st.set_page_config(layout="wide")
st.title("Well Trajectory Planner")
subtitle_slot = st.empty()

# Custom CSS for styling
st.markdown("""
<style>
div[data-testid="stDataFrame"] {
    width: 100% !important;
}
.dataframe th, .dataframe td {
    white-space: nowrap;
    text-align: right;
}
.distance-good {
    color: #2ecc71;
    font-weight: bold;
}
.distance-bad {
    color: #e74c3c;
    font-weight: bold;
}
.copy-button {
    float: right;
    margin-top: -40px;
    margin-right: 10px;
}
.td-warning {
    color: red;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)

# Session state to preserve calculation results
if 'results_calculated' not in st.session_state:
    st.session_state.results_calculated = False
    st.session_state.summary_df = None
    st.session_state.detailed_df = None
    st.session_state.by_well = ""
    st.session_state.by_field = ""
    st.session_state.by_company = ""
    st.session_state.design_version = ""
    st.session_state.td_mode = "nearest"
    st.session_state.custom_td = 0.0

for _nudge_key, _nudge_default in NUDGE_DEFAULTS.items():
    if _nudge_key not in st.session_state:
        st.session_state[_nudge_key] = _nudge_default

# Load saved data
st.header("Load Previous Calculation")
uploaded_file = st.file_uploader("Upload saved trajectory data (.pkl)", type=["pkl"])
if uploaded_file is not None:
    try:
        # Load data from pickle file
        saved_data = apply_saved_defaults(pickle.load(uploaded_file))
        st.session_state.update(saved_data)
        st.success("Data successfully loaded!")
    except Exception as e:
        st.error(f"Error loading file: {str(e)}")

# General Information
st.header("General Information")
col1, col2, col3, col4 = st.columns(4)
with col1:
    by_well = st.text_input("By Well", value=st.session_state.by_well)
with col2:
    by_field = st.text_input("By Field", value=st.session_state.by_field)
with col3:
    by_company = st.text_input("By Company", value=st.session_state.by_company)
with col4:
    design_version = st.text_input("Design Version", value=st.session_state.design_version)

# Surface Point
st.header("Surface Point")
col1, col2, col3, col4 = st.columns(4)
with col1:
    surface_northing = st.number_input("Northing (m)", value=9202757.149, format="%.2f")
with col2:
    surface_easting = st.number_input("Easting (m)", value=377233.268, format="%.2f")
with col3:
    ground_level = st.number_input("Ground Level (mASL)", value=1000.00, format="%.2f")
with col4:
    rig_elevation = st.number_input("Rig Elevation (m)", value=0.00, format="%.2f")

rkb_elevation = ground_level + rig_elevation
st.markdown(f"**RKB Elevation, mASL:** {rkb_elevation:,.2f}")

# Subsurface Target
st.header("Subsurface Target")
col1, col2, col3 = st.columns(3)
with col1:
    target_northing = st.number_input("Target Northing (m)", value=9202081.409, format="%.2f")
with col2:
    target_easting = st.number_input("Target Easting (m)", value=377153.018, format="%.2f")
with col3:
    target_depth = st.number_input("Target Depth (mASL)", value=-1690.74, format="%.2f")

# Design Parameters
st.header("Design Parameters")

enable_nudge = st.checkbox("Enable nudging", key="enable_nudge")
if enable_nudge:
    subtitle_slot.markdown(
        "**by Rigsis Drilling Team. Nudged well: vertical to the nudge start, "
        "build at the nudge BUR along the nudge azimuth, hold that attitude to KOP, "
        "then minimum-curvature build and turn to the target. Azimuth may vary.**"
    )
    st.caption(
        "Drill vertical from surface to the nudge start depth, then build at the nudge BUR "
        "toward the nudge azimuth until the nudge inclination is reached. "
        "Hold that attitude if the main-design KOP is deeper. "
        "The main design then builds and turns, by minimum curvature, on to the target. "
        "Its KOP must be below the end of the nudge."
    )
    nudge_c1, nudge_c2, nudge_c3, nudge_c4 = st.columns(4)
    with nudge_c1:
        st.number_input(
            "Nudge Start Depth (MD, m)",
            min_value=0.0,
            step=10.0,
            format="%.2f",
            key="nudge_start_md",
        )
    with nudge_c2:
        st.number_input(
            "Nudge Azimuth (deg)",
            min_value=0.0,
            max_value=360.0,
            step=1.0,
            format="%.2f",
            key="nudge_azimuth",
        )
    with nudge_c3:
        st.number_input(
            "Nudge Inclination (deg)",
            min_value=0.1,
            max_value=89.9,
            step=0.5,
            format="%.2f",
            key="nudge_inc",
            help="Inclination at the end of the nudge.",
        )
    with nudge_c4:
        st.number_input(
            "Nudge BUR (deg / 30 m)",
            min_value=0.1,
            step=0.1,
            format="%.2f",
            key="nudge_bur",
        )
else:
    subtitle_slot.markdown(
        "**by Rigsis Drilling Team. For J-Type Well with constant Azimuth. Minimum Curvature method.**"
    )

calculation_method = st.radio("Calculation Method", 
                            ["KOP + Inclination", "KOP + BUR", "Inclination + BUR"])

if calculation_method == "KOP + Inclination":
    col1, col2 = st.columns(2)
    with col1:
        kop = st.number_input("KOP (m)", value=500.00, format="%.2f")
    with col2:
        target_inc = st.number_input("Target Inclination (deg)", value=30.00, format="%.2f")
    bur = None
elif calculation_method == "KOP + BUR":
    col1, col2 = st.columns(2)
    with col1:
        kop = st.number_input("KOP (m)", value=500.00, format="%.2f")
    with col2:
        bur = st.number_input("BUR (deg/30m)", value=2.00, format="%.2f")
    target_inc = None
else:  # Inclination + BUR
    col1, col2 = st.columns(2)
    with col1:
        target_inc = st.number_input("Target Inclination (deg)", value=30.00, format="%.2f")
    with col2:
        bur = st.number_input("BUR (deg/30m)", value=2.00, format="%.2f")
    kop = None

# TD Mode Selection
st.subheader("Total Depth (TD) Settings")
td_mode = st.radio("TD Mode", 
                   ["Automatic Standdown Depth (Nearest 30mMD Multiple after Target Depth)", "Custom Depth"], 
                   index=0 if st.session_state.td_mode == "nearest" else 1)
if td_mode == "Custom Depth":
    custom_td = st.number_input("Custom TD (mMD)", 
                               min_value=0.0, 
                               value=st.session_state.custom_td if st.session_state.custom_td > 0 else 0.0,
                               format="%.2f")
else:
    custom_td = 0.0

# Update session state for TD settings
st.session_state.td_mode = "nearest" if td_mode == "Automatic Standdown Depth (Nearest 30mMD Multiple after Target Depth)" else "custom"
st.session_state.custom_td = custom_td

# Place Calculate Trajectory and Download Design Work buttons side by side
col1, col2 = st.columns([1, 2])
with col1:
    if st.button("Calculate Trajectory"):
        if enable_nudge:
            try:
                summary_df, detailed_df, distance_m, td_adjusted = calculate_nudged_trajectory(
                    surface_northing,
                    surface_easting,
                    rkb_elevation,
                    target_northing,
                    target_easting,
                    target_depth,
                    float(st.session_state.nudge_start_md),
                    float(st.session_state.nudge_azimuth),
                    float(st.session_state.nudge_inc),
                    float(st.session_state.nudge_bur),
                    calculation_method,
                    kop=None if kop is None else float(kop),
                    bur=None if bur is None else float(bur),
                    target_inc=None if target_inc is None else float(target_inc),
                    td_mode=st.session_state.td_mode,
                    custom_td=custom_td,
                )
                st.session_state.update({
                    'results_calculated': True,
                    'summary_df': summary_df,
                    'detailed_df': detailed_df,
                    'distance_to_target': distance_m,
                    'surface_northing': surface_northing,
                    'surface_easting': surface_easting,
                    'target_northing': target_northing,
                    'target_easting': target_easting,
                    'target_depth': target_depth,
                    'rkb_elevation': rkb_elevation,
                    'by_well': by_well,
                    'by_field': by_field,
                    'by_company': by_company,
                    'design_version': design_version,
                    'td_mode': st.session_state.td_mode,
                    'custom_td': custom_td,
                    'td_adjusted': td_adjusted,
                })
            except ValueError as exc:
                st.session_state.results_calculated = False
                st.error(str(exc))
        else:
            delta_tvd = (rkb_elevation - target_depth)
            delta_h = sqrt((target_northing - surface_northing)**2 + 
                        (target_easting - surface_easting)**2)
        
            if calculation_method == "KOP + Inclination":
                # Exact solution for BUR
                alpha_rad = radians(target_inc)
                numerator = delta_h - (delta_tvd - kop) * tan(alpha_rad)
                denominator = (1 - cos(alpha_rad)) - sin(alpha_rad) * tan(alpha_rad)
                radius = numerator / denominator
                bur = degrees(1/radius) * 30  # Convert to °/30m
            
                summary_df, detailed_df, hd_target, delta_h, td_adjusted = calculate_trajectory(
                    surface_northing, surface_easting, rkb_elevation,
                    target_northing, target_easting, target_depth,
                    kop, bur, target_inc, st.session_state.td_mode, custom_td
                )

            elif calculation_method == "KOP + BUR":
                # Solve α numerically
                radius = 1 / (bur * (np.pi/180) / 30)
            
                def f(alpha):
                    alpha_rad = radians(alpha)
                    hd = radius * (1 - cos(alpha_rad))
                    tvd = kop + radius * sin(alpha_rad)
                    remaining_tvd = delta_tvd - tvd
                    hd += remaining_tvd * tan(alpha_rad)
                    return hd - delta_h
            
                # Bisection method
                alpha_low, alpha_high = 0.1, 89.9
                for _ in range(20):
                    alpha_mid = (alpha_low + alpha_high)/2
                    if f(alpha_mid) * f(alpha_low) < 0:
                        alpha_high = alpha_mid
                    else:
                        alpha_low = alpha_mid
                inc = (alpha_low + alpha_high)/2
            
                summary_df, detailed_df, hd_target, delta_h, td_adjusted = calculate_trajectory(
                    surface_northing, surface_easting, rkb_elevation,
                    target_northing, target_easting, target_depth,
                    kop, bur, inc, st.session_state.td_mode, custom_td
                )

            else:  # Inclination + BUR
                radius = 1 / (bur * (np.pi/180) / 30)
                alpha_rad = radians(target_inc)
            
                kop = delta_tvd - delta_h * (1/tan(alpha_rad)) - radius * ((1 - cos(alpha_rad))/sin(alpha_rad))
            
                summary_df, detailed_df, hd_target, delta_h, td_adjusted = calculate_trajectory(
                    surface_northing, surface_easting, rkb_elevation,
                    target_northing, target_easting, target_depth,
                    kop, bur, target_inc, st.session_state.td_mode, custom_td
                )
        
            # Store results in session state
            st.session_state.update({
                'results_calculated': True,
                'summary_df': summary_df,
                'detailed_df': detailed_df,
                'distance_to_target': abs(delta_h - hd_target),
                'surface_northing': surface_northing,
                'surface_easting': surface_easting,
                'target_northing': target_northing,
                'target_easting': target_easting,
                'target_depth': target_depth,
                'rkb_elevation': rkb_elevation,
                'by_well': by_well,
                'by_field': by_field,
                'by_company': by_company,
                'design_version': design_version,
                'td_mode': st.session_state.td_mode,
                'custom_td': custom_td,
                'td_adjusted': td_adjusted,
            })

with col2:
    if st.session_state.results_calculated:
        # Buffer untuk menyimpan file Pickle
        pickle_buffer = io.BytesIO()
        pickle.dump(pack_design_work(st.session_state), pickle_buffer)
        # Tombol download untuk file Pickle
        safe_well = st.session_state.by_well.replace(" ", "_").replace("/", "_").replace("\\", "_") if st.session_state.by_well else "UnknownWell"
        safe_field = st.session_state.by_field.replace(" ", "_").replace("/", "_").replace("\\", "_") if st.session_state.by_field else "UnknownField"
        safe_company = st.session_state.by_company.replace(" ", "_").replace("/", "_").replace("\\", "_") if st.session_state.by_company else "UnknownCompany"
        safe_version = st.session_state.design_version.replace(" ", "_").replace("/", "_").replace("\\", "_") if st.session_state.design_version else "v1"
        pickle_filename = f"{safe_well}_{safe_field}_{safe_company}_{safe_version}.pkl"
        st.download_button(
            label="Download Design Work (you can load the same work later)",
            data=pickle_buffer,
            file_name=pickle_filename,
            mime="application/octet-stream",
            key="download_design_work"
        )

# Display results if they exist
if st.session_state.results_calculated:
    # Calculate distance to target
    distance_to_target = st.session_state.distance_to_target
    
    # Format the output DataFrame with proper number formatting
    st.header("Trajectory Results Summary")
    
    # Create columns for distance display and download button
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Display distance with color coding
        if distance_to_target <= 1.0:
            st.markdown(f"**Distance to target = <span class='distance-good'>{distance_to_target:,.2f} m</span>**", unsafe_allow_html=True)
        else:
            st.markdown(f"**Distance to target = <span class='distance-bad'>{distance_to_target:,.2f} m</span>**", unsafe_allow_html=True)
    
    with col2:
        # Buffer untuk menyimpan file Excel
        buffer = io.BytesIO()
        # Konversi DataFrame ke Excel
        with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
            st.session_state.summary_df.to_excel(writer, index=False, sheet_name='Summary')
        # Tombol download untuk file Excel
        st.download_button(
            label="📥 Download Excel Sheet (Summary)",
            data=buffer,
            file_name="trajectory_summary.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="download_summary_excel"
        )
    
    # Display the styled dataframe
    st.dataframe(
        st.session_state.summary_df.style.format({
            'MD': '{:,.2f}',
            'TVD': '{:,.2f}',
            'Inc': '{:,.2f}',
            'Azimuth': '{:,.2f}',
            'N+': '{:,.2f}',
            'E+': '{:,.2f}',
            'Northing': '{:,.2f}',
            'Easting': '{:,.2f}',
            'Displacement': '{:,.2f}',
            'TVDSS': '{:,.2f}',
            'BUR': '{:,.2f}'
        }),
        use_container_width=True
    )
    
    # Display warning if TD was adjusted
    if st.session_state.td_adjusted:
        st.markdown(
            "<p class='td-warning'>Your proposed TD is below Target MD (based on calculation). "
            "Therefore, the TD is set to be standdown depth.</p>",
            unsafe_allow_html=True
        )
    
    # Trajectory Visualization
    st.header("Trajectory Visualization")
    
    try:
        # Prepare data
        df_viz = st.session_state.detailed_df
        target_disp = sqrt((st.session_state.target_northing - st.session_state.surface_northing)**2 + 
                        (st.session_state.target_easting - st.session_state.surface_easting)**2)
        target_tvd = st.session_state.rkb_elevation - st.session_state.target_depth
        
        # Create two columns with equal width
        col1, col2 = st.columns(2)
        
        # Common width for both plots
        plot_width = 6
        
        with col1:
            # 1. Vertical View Plot (1:2 aspect ratio)
            fig1 = plt.figure(figsize=(plot_width/2, plot_width))  # Width:Height = 2:1
            ax1 = fig1.add_subplot(111)
            
            ax1.plot(df_viz['Displacement'], df_viz['TVD'], 'b-', linewidth=2, label='Trajectory')
            ax1.plot(target_disp, target_tvd, 'rx', markersize=5, label='Target')
            
            # Set limits
            x_padding = max(df_viz['Displacement']) * 0.1
            ax1.set_xlim(-100, max(df_viz['Displacement']) + x_padding)
            
            y_padding = max(df_viz['TVD']) * 0.1
            ax1.set_ylim(max(df_viz['TVD']) + y_padding, min(df_viz['TVD']) - y_padding)
            
            ax1.set_xlabel('Displacement (m)', fontsize=5, fontweight='bold')
            ax1.set_ylabel('TVD (m)', fontsize=5, fontweight='bold')
            ax1.set_title('VERTICAL VIEW', fontsize=6, fontweight='bold')
            ax1.grid(True, linestyle=':', alpha=0.5)
            ax1.legend(loc='upper right', fontsize=4.5)
            
            st.pyplot(fig1)
            plt.close()
        
        with col2:
            # 2. Azimuth View Plot (1:1 aspect ratio) - Centered at (0,0)
            fig2 = plt.figure(figsize=(plot_width, plot_width))
            ax2 = fig2.add_subplot(111)
            
            # Plot relative to surface location (0,0)
            ax2.plot(df_viz['E+'], df_viz['N+'], 'b-', linewidth=2, label='Trajectory')
            
            # Target point relative to surface
            target_eplus = st.session_state.target_easting - st.session_state.surface_easting
            target_nplus = st.session_state.target_northing - st.session_state.surface_northing
            ax2.plot(target_eplus, target_nplus, 'rx', markersize=10, label='Target')
            
            # Calculate boundaries with 20% padding
            max_eplus = max(abs(max(df_viz['E+'])), abs(min(df_viz['E+'])), abs(target_eplus))
            max_nplus = max(abs(max(df_viz['N+'])), abs(min(df_viz['N+'])), abs(target_nplus))
            plot_range = max(max_eplus, max_nplus) * 1.2
            
            # Set axis limits centered at (0,0)
            ax2.set_xlim(-plot_range, plot_range)
            ax2.set_ylim(-plot_range, plot_range)
            ax2.set_aspect('equal')
            
            # Add origin (0,0) marker
            ax2.plot(0, 0, 'ko', markersize=8, label='Surface (0,0)')
            
            # Add axis lines
            ax2.axhline(0, color='gray', linestyle='--', linewidth=0.5)
            ax2.axvline(0, color='gray', linestyle='--', linewidth=0.5)
            
            ax2.set_xlabel('E+', fontsize=10, fontweight='bold')
            ax2.set_ylabel('N+', fontsize=10, fontweight='bold')
            ax2.set_title('AZIMUTH VIEW', fontsize=12, fontweight='bold')
            ax2.grid(True, linestyle=':', alpha=0.5)
            ax2.legend(loc='best', fontsize=9)
            
            st.pyplot(fig2)
            plt.close()
            
    except Exception as e:
        st.error(f"Error creating plots: {str(e)}")
        
    # Detailed Survey Results
    st.header("Detailed Survey Results")
    
    # Create column for download button
    col1, col2 = st.columns([3, 1])
    
    with col2:
        # Buffer untuk menyimpan file Excel
        buffer = io.BytesIO()
        # Konversi DataFrame ke Excel
        with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
            st.session_state.detailed_df.to_excel(writer, index=False, sheet_name='Detailed')
        # Tombol download untuk file Excel
        st.download_button(
            label="📥 Download Excel Sheet (Detailed)",
            data=buffer,
            file_name="detailed_survey.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="download_detailed_excel"
        )
    
    # Display the detailed survey dataframe
    st.dataframe(
        st.session_state.detailed_df.style.format({
            'MD': '{:,.2f}',
            'TVD': '{:,.2f}',
            'Inc': '{:,.2f}',
            'Azimuth': '{:,.2f}',
            'N+': '{:,.2f}',
            'E+': '{:,.2f}',
            'Northing': '{:,.2f}',
            'Easting': '{:,.2f}',
            'Displacement': '{:,.2f}',
            'TVDSS': '{:,.2f}',
            'BUR': '{:,.2f}'
        }),
        use_container_width=True,
        height=min(600, (len(st.session_state.detailed_df) + 1) * 35 + 3)
    )

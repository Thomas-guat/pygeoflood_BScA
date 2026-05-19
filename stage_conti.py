"""
stage_continuity_q.py
=====================
Derives per-segment discharge from a previously computed FIM by enforcing
stage continuity at each segment transition:

  1) First FIM is computed with a uniform Q_gauge (HQ100) using the existing workflow.
  2) For each upstream segment, the water depth is sampled from the FIM raster
     at the geographic transition to the downstream neighbour.
  3) This depth is inverted through the upstream segment's SRC to obtain Q_upstream.
  4) Monotonicity constraint: Q_upstream <= Q_downstream.
  5) At confluences, discharge is split proportionally to segment catchment area.
  6) FIM is computed a second time with the new Qs (pragmatic, no iteration to convergence).
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio as rio
from shapely.geometry import Point


# ─────────────────────────────────────────────────────────────────────────────
# Topology helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_segment_topology(
    seg_net: gpd.GeoDataFrame,
    tol: float = 1.0,
) -> tuple[dict, dict]:
    """
    Builds the topology from a segmented channel network.

    Convention in pyGeoFlood: flow direction = line direction,
    i.e. coords[0] = upstream end, coords[-1] = downstream end of a segment.
    Two segments A (downstream) and B (upstream) are connected when
    start(A) == end(B) within the tolerance.

    The implementation uses hash-based snapping to a tolerance grid,
    making it O(n) instead of O(n²) and robust against pixel offsets between
    segments (e.g. diagonal offset of 2.83 m at 2 m pixels).

    Returns
    -------
    downstream_of : dict[hydroid -> hydroid]
    upstream_of : dict[hydroid -> list[hydroid]]
    """
    hids = seg_net["HYDROID"].astype(int).values
    lines = seg_net.geometry.values

    # Snap coordinates to a grid of cell size `tol`.
    # Two points with the same key are within ~tol of each other.
    def _key(pt):
        return (round(pt[0] / tol) * tol, round(pt[1] / tol) * tol)

    # For each node key: which segments start there?
    starts_at: dict[tuple, list[int]] = defaultdict(list)
    for i, line in enumerate(lines):
        starts_at[_key(line.coords[0])].append(i)

    downstream_of: dict[int, int] = {}
    upstream_of: dict[int, list[int]] = defaultdict(list)

    # For each segment B: find every segment A that starts where B ends.
    # B is then upstream of A.
    # For diagonal offsets: also check the 8 neighbouring grid cells.
    neighbour_offsets = [(dx, dy) for dx in (-tol, 0, tol) for dy in (-tol, 0, tol)]

    for b_idx, line in enumerate(lines):
        end_x, end_y = line.coords[-1]
        end_key = (round(end_x / tol) * tol, round(end_y / tol) * tol)

        downstream_candidates: list[int] = []
        for dx, dy in neighbour_offsets:
            key = (end_key[0] + dx, end_key[1] + dy)
            downstream_candidates.extend(starts_at.get(key, []))

        if not downstream_candidates:
            continue

        # If multiple candidates, pick the geometrically closest one
        best_a_idx = None
        best_dist = float("inf")
        for a_idx in downstream_candidates:
            if a_idx == b_idx:
                continue
            sx, sy = lines[a_idx].coords[0]
            d = ((sx - end_x) ** 2 + (sy - end_y) ** 2) ** 0.5
            if d < best_dist and d <= tol * 1.5:
                best_dist = d
                best_a_idx = a_idx

        if best_a_idx is not None:
            hid_b = int(hids[b_idx])
            hid_a = int(hids[best_a_idx])
            downstream_of[hid_b] = hid_a
            upstream_of[hid_a].append(hid_b)

    return downstream_of, dict(upstream_of)


def _find_gauge_hydroid(
    gauge_gdf: gpd.GeoDataFrame,
    seg_catch: gpd.GeoDataFrame,
    seg_net: gpd.GeoDataFrame,
) -> int:
    """
    Determines the HYDROID of the segment whose catchment contains the gauge.
    Falls back to the nearest segment if point-in-polygon fails.
    """
    gauge_gdf = gauge_gdf.to_crs(seg_catch.crs)
    joined = gpd.sjoin(
        gauge_gdf,
        seg_catch[["HYDROID", "geometry"]],
        how="left",
        predicate="within",
    )
    hid = joined["HYDROID"].iloc[0]
    if pd.isna(hid):
        g = gauge_gdf.geometry.iloc[0]
        dists = seg_net.geometry.distance(g)
        hid = int(seg_net.loc[dists.idxmin(), "HYDROID"])
        print(f"  ⚠ Gauge does not lie within any segment catchment, "
              f"falling back to nearest segment: HYDROID={hid}")
    return int(hid)


# ─────────────────────────────────────────────────────────────────────────────
# Stage sampling at segment transitions
# ─────────────────────────────────────────────────────────────────────────────

def _sample_stage_at_point(
    fim_src: rio.io.DatasetReader,
    pt: Point,
    window_px: int = 3,
) -> float:
    """
    Samples water depth from a FIM raster within a window around a point.
    Returns the median of valid pixels (robust against outliers).
    """
    row, col = fim_src.index(pt.x, pt.y)
    half = window_px // 2
    r0, r1 = max(0, row - half), min(fim_src.height, row + half + 1)
    c0, c1 = max(0, col - half), min(fim_src.width, col + half + 1)
    if r1 <= r0 or c1 <= c0:
        return np.nan

    win = rio.windows.Window(c0, r0, c1 - c0, r1 - r0)
    data = fim_src.read(1, window=win).astype(float)
    nd = fim_src.nodata
    if nd is not None:
        data[data == nd] = np.nan
    data[data <= 0] = np.nan

    if np.all(np.isnan(data)):
        return np.nan
    return float(np.nanmedian(data))


def _invert_src(
    src_segment: pd.DataFrame,
    stage_m: float,
) -> float:
    """
    Inverse SRC interpolation: given a stage, return the corresponding Q.
    """
    stages = src_segment["Stage_m"].values
    qs = src_segment["Discharge_cms"].values

    if stage_m <= stages[0]:
        return float(qs[0])
    if stage_m >= stages[-1]:
        return np.nan
    return float(np.interp(stage_m, stages, qs))


# ─────────────────────────────────────────────────────────────────────────────
# Main function
# ─────────────────────────────────────────────────────────────────────────────

def derive_q_per_segment_from_fim(
    fim_path: str,
    src_path: str,
    segmented_channel_network_path: str,
    segment_catchments_vector_path: str,
    gauge_shp_path: str,
    q_at_gauge: float,
    out_csv_path: str,
    window_px: int = 3,
    topology_tol: float | None = None,
    verbose: bool = True,
) -> str:
    """
    Derives per-segment discharge via stage continuity at transitions.

    Parameters
    ----------
    topology_tol : float | None
        Tolerance in CRS units (m for LV95) for endpoint matching.
        If None, it is determined automatically from the pixel size
        (3 × pixel size, minimum 1.0 m).
    """
    seg_net = gpd.read_file(segmented_channel_network_path)
    seg_catch = gpd.read_file(segment_catchments_vector_path)
    gauge = gpd.read_file(gauge_shp_path)
    src = pd.read_csv(src_path)
    src = src.sort_values(["HYDROID", "Stage_m"]).reset_index(drop=True)

    if seg_net.crs != seg_catch.crs:
        seg_catch = seg_catch.to_crs(seg_net.crs)

    # ── Read pixel size and set adaptive tolerance ────────────────────────────
    with rio.open(fim_path) as _s:
        pixel_size = abs(_s.transform.a)

    if topology_tol is None:
        # 3 × pixel size covers diagonal offset (√2 ≈ 1.41) plus buffer
        topology_tol_effective = max(1.0, 3.0 * pixel_size)
    else:
        topology_tol_effective = topology_tol

    # ── DEBUG: line direction (first few segments only) ───────────────────────
    if verbose:
        print("\n  ── DEBUG: line direction (sample) ──")
        for i in range(min(5, len(seg_net))):
            line = seg_net.geometry.iloc[i]
            hid = int(seg_net["HYDROID"].iloc[i])
            p0 = line.coords[0]
            p1 = line.coords[-1]
            print(f"  HID {hid}: coords[0]=({p0[0]:.0f},{p0[1]:.0f})  "
                  f"coords[-1]=({p1[0]:.0f},{p1[1]:.0f})")
        g_dbg = gauge.to_crs(seg_net.crs).geometry.iloc[0]
        print(f"  Gauge: ({g_dbg.x:.0f}, {g_dbg.y:.0f})")
        print(f"  Pixel size:         {pixel_size:.2f} m")
        print(f"  Topology tolerance: {topology_tol_effective:.2f} m")

    # ── Build topology ────────────────────────────────────────────────────────
    downstream_of, upstream_of = _build_segment_topology(
        seg_net, tol=topology_tol_effective
    )
    all_hids = set(seg_net["HYDROID"].astype(int).values)

    if verbose:
        n_with_dn = len(downstream_of)
        n_with_up = sum(1 for v in upstream_of.values() if v)
        n_leaves  = len(all_hids) - n_with_up   # headwaters (no upstream neighbour)
        n_outlets = len(all_hids) - n_with_dn   # outlets (no downstream neighbour)
        print(f"\n  Topology built:")
        print(f"    Total segments:                {len(all_hids)}")
        print(f"    With downstream neighbour:     {n_with_dn}")
        print(f"    With upstream neighbour:       {n_with_up}")
        print(f"    Outlets (no downstream):       {n_outlets}")
        print(f"    Leaves / headwaters (no up):   {n_leaves}")

    # ── Determine gauge segment ───────────────────────────────────────────────
    gauge_hid = _find_gauge_hydroid(gauge, seg_catch, seg_net)
    if verbose:
        print(f"  Gauge segment: HYDROID = {gauge_hid}")

    # ── Segment areas for confluence splitting ────────────────────────────────
    if "AreaSqKm" in seg_catch.columns:
        area_map = dict(zip(seg_catch["HYDROID"].astype(int),
                            seg_catch["AreaSqKm"].astype(float)))
    else:
        seg_catch["_A"] = seg_catch.geometry.area / 1e6
        area_map = dict(zip(seg_catch["HYDROID"].astype(int),
                            seg_catch["_A"].astype(float)))

    # ── Initialisation: gauge + all downstream-of-gauge segments get Q_gauge ─
    q_per_seg: dict[int, float] = {}
    q_per_seg[gauge_hid] = float(q_at_gauge)
    cur = gauge_hid
    while cur in downstream_of:
        cur = downstream_of[cur]
        q_per_seg[cur] = float(q_at_gauge)

    # Start/end points per segment as Point (for sampling)
    seg_net_indexed = seg_net.set_index(seg_net["HYDROID"].astype(int))

    def transition_point(upstream_hid: int) -> Point:
        line = seg_net_indexed.loc[upstream_hid].geometry
        return Point(line.coords[-1])

    # ── BFS upstream ──────────────────────────────────────────────────────────
    if verbose:
        print(f"\n  Starting stage back-propagation upstream from gauge...")

    stats = {"set_by_stage": 0, "capped_monotonic": 0,
             "nan_fallback": 0, "branch_split": 0, "no_water": 0}

    with rio.open(fim_path) as fim_src:
        # BFS starts at the gauge AND all downstream-of-gauge segments so that
        # their tributaries (if any) are also reached.
        queue: deque[int] = deque(list(q_per_seg.keys()))
        visited: set[int] = set(q_per_seg.keys())

        while queue:
            a_hid = queue.popleft()
            q_a = q_per_seg[a_hid]
            ups = upstream_of.get(a_hid, [])
            if not ups:
                continue

            ups_data = []
            for b_hid in ups:
                if b_hid in visited:
                    continue
                pt = transition_point(b_hid)
                h_boundary = _sample_stage_at_point(fim_src, pt, window_px=window_px)
                ups_data.append((b_hid, h_boundary))

            if not ups_data:
                continue

            # Raw Q values via SRC inversion
            raw_qs: dict[int, float] = {}
            for b_hid, h_boundary in ups_data:
                if np.isnan(h_boundary):
                    raw_qs[b_hid] = 0.0
                    stats["no_water"] += 1
                    continue

                src_b = src[src["HYDROID"] == b_hid]
                if src_b.empty:
                    a_b = area_map.get(b_hid, 0.0)
                    a_a = area_map.get(a_hid, 1.0)
                    raw_qs[b_hid] = q_a * (a_b / a_a) if a_a > 0 else 0.0
                    stats["nan_fallback"] += 1
                    continue

                q_b_raw = _invert_src(src_b, h_boundary)
                if np.isnan(q_b_raw):
                    q_b_raw = q_a
                    stats["nan_fallback"] += 1
                # Debug: what does SRC_A give at this stage?
                src_a = src[src["HYDROID"] == a_hid]
                q_a_check = _invert_src(src_a, h_boundary) if not src_a.empty else np.nan
                print(f"  A={a_hid} Q_A={q_a:.2f}  →  B={b_hid}  "
                      f"h_boundary={h_boundary:.3f}m  "
                      f"Q_B(SRC_B)={q_b_raw:.2f}  "
                      f"Q_check(SRC_A)={q_a_check:.2f}")
                raw_qs[b_hid] = q_b_raw

            # Mass balance at confluences
            total_raw = sum(raw_qs.values())
            if len(raw_qs) > 1 and total_raw > q_a and total_raw > 0:
                scale = q_a / total_raw
                for b_hid in raw_qs:
                    raw_qs[b_hid] *= scale
                stats["branch_split"] += 1

            # Per-segment monotonicity constraint
            for b_hid, q_b in raw_qs.items():
                if q_b > q_a:
                    q_b = q_a
                    stats["capped_monotonic"] += 1
                else:
                    stats["set_by_stage"] += 1
                q_per_seg[b_hid] = float(max(0.0, q_b))
                visited.add(b_hid)
                queue.append(b_hid)

    # ── Unvisited segments (disconnected / isolated) get Q = 0 ───────────────
    unvisited = all_hids - set(q_per_seg.keys())
    for hid in unvisited:
        q_per_seg[hid] = 0.0

    # ── Write CSV ─────────────────────────────────────────────────────────────
    df_out = pd.DataFrame({
        "HYDROID":      sorted(q_per_seg.keys()),
        "streamflow": [q_per_seg[h] for h in sorted(q_per_seg.keys())],
    })
    df_out.to_csv(out_csv_path, index=False)

    if verbose:
        qs = df_out["streamflow"].values
        qs_nz = qs[qs > 0]
        print(f"\n  ── Q derivation complete ──")
        print(f"  Segments with Q:       {len(df_out)} (of which {len(qs_nz)} > 0)")
        print(f"  Q at gauge:            {q_at_gauge:.2f} m³/s")
        if len(qs_nz) > 0:
            print(f"  Q range:               {qs_nz.min():.2f} – {qs_nz.max():.2f} m³/s")
            print(f"  Q median:              {np.median(qs_nz):.2f} m³/s")
        print(f"\n  Statistics:")
        print(f"    Set via stage:         {stats['set_by_stage']}")
        print(f"    Monotonicity cap:      {stats['capped_monotonic']}")
        print(f"    NaN fallback:          {stats['nan_fallback']}")
        print(f"    Confluence split:      {stats['branch_split']}")
        print(f"    No water:              {stats['no_water']}")
        print(f"    Unvisited → 0:         {len(unvisited)}")
        print(f"  CSV written:             {out_csv_path}")

    return out_csv_path
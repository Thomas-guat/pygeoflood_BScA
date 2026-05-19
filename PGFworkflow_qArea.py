"""
PGFworkflow_qArea.py
================
pyGeoFlood Workflow – Discharge scaled by upstream catchment area
  • Channel network extracted internally via cost function
  • Discharge per segment scaled proportionally to cumulative upstream area:
      Q_seg = Q_gauge * (A_cum_seg / A_cum_gauge)^n
  • Uniform depth from MeteoSwiss NetCDF (100-year return period)
"""

from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio as rio
from pygeoflood import pyGeoFlood

from pgf_utils import (
    prepare_catchment, prepare_dem, prepare_flowline, init_pgf,
    run_base_pgf_steps, compute_hq100_gumbel, get_uniform_depth_from_nc,
    merge_fim_fsm, print_output_files,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION – EDIT HERE
# ─────────────────────────────────────────────────────────────────────────────
CATCHMENT_ID            = "2327"
RESOLUTION              = "_2_"          # "_2_" | "_0.5_"
RESOLUTION_LABEL        = "2m"           # "2m"  | "0.5m"
RAINFALL_DURATION       = "60-minute"    # "2-minute" | ... | "72-hour"

_DIR                    = f"Catchment_{CATCHMENT_ID}_V5_qArea"
CATCHMENT_SHP           = "Input_for_PGF/camels_ch/catchment_delineations/CAMELS_CH_sub_catchments.shp"
GAUGE_SHP               = "Input_for_PGF/camels_ch/catchment_delineations/CAMELS_CH_gauging_stations.shp"
FLOWLINE_SHP            = "Input_for_PGF/FLOZ_LV95/LV95/FLOZ.shp"
LAND_COVER_SHP          = "Input_for_PGF/TLM_BB/TLMswissTLM3D_BODENBEDECKUNG_OST.shp"
DEM                     = f"{_DIR}/swissalti3d{RESOLUTION}merged.tif"
NC                      = f"Input_for_PGF/Meteo/climate-precipitation-maps-returnperiod-data_{RAINFALL_DURATION}-sum.nc"

PROB_IDX                = 2              # 0 = 2.5% | 1 = 50% (median) | 2 = 97.5%
RETURN_PERIOD           = 100            # 2 | 5 | 10 | 20 | 30 | 50 | 100 | 200 | 300

GAUGE_FILE              = f"Input_for_PGF/camels_ch/timeseries/observation_based/CAMELS_CH_obs_based_{CATCHMENT_ID}.csv"
Q_FOEN                  = 0              # > 0: use this value instead of the Gumbel HQ100
COL_DATE                = "date"
COL_Q                   = "discharge_vol(m3/s)"
USE_ANNUAL_MAX_DIRECTLY = False          # True: gauge file already contains annual maxima

GAUGE_ID                = int(CATCHMENT_ID)
GAUGE_ID_COL            = "gauge_id"
UNIFORM_DEPTH_OVERRIDE  = 0              # > 0: use this uniform depth directly (in metres)
STREAMORDER_COL         = "FLOZ"
REMOVE_ORDERS           = [1, 2]         # stream orders to remove

SCALING_EXPONENT        = 1.0            # exponent for area-based Q scaling (1.0 = linear)

USE_BBOX = False                         # True: run PGF on bbox only | False: full catchment
BBOX = {
    "xmin": 2_723_500,
    "xmax": 2_729_000,
    "ymin": 1_267_000,
    "ymax": 1_272_200,
}

OUT_DIR  = Path(_DIR) / RESOLUTION_LABEL
OUT_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# QwArea core function: discharge per segment from cumulative catchment area
# ─────────────────────────────────────────────────────────────────────────────

def build_streamflow_per_segment(
    pgf: pyGeoFlood,
    hq100_at_gauge: float,
    gauge_shp_path: str,
    segment_catchments_vector_path: str,
    segmented_channel_network_path: str,
    out_csv_path: str,
    scaling_exponent: float = 1.0,
) -> str:
    """
    Build a CSV of per-segment discharge scaled by cumulative upstream catchment area.

    Q_seg = Q_gauge * (A_cum_seg / A_cum_gauge)^n

    Uses hash-based topology snapping (robust against diagonal pixel offsets
    of ~√2 * pixel_size in pyGeoFlood vectorisations).

    Returns
    -------
    out_csv_path : str
    """
    seg_catch = gpd.read_file(segment_catchments_vector_path)
    seg_net   = gpd.read_file(segmented_channel_network_path)
    gauge     = gpd.read_file(gauge_shp_path).to_crs(seg_catch.crs)

    with rio.open(str(pgf.dem_path)) as _s:
        pixel_size = abs(_s.transform.a)
    tol = max(1.0, 3.0 * pixel_size)
    print(f"  Pixel size:         {pixel_size:.2f} m")
    print(f"  Topology tolerance: {tol:.2f} m")

    # Locate gauge segment
    gauge_hydroid = gpd.sjoin(
        gauge, seg_catch[["HYDROID", "geometry"]],
        how="left", predicate="within"
    )["HYDROID"].iloc[0]
    if pd.isna(gauge_hydroid):
        seg_catch["dist"] = seg_catch.geometry.distance(gauge.geometry.iloc[0])
        gauge_hydroid = int(seg_catch.loc[seg_catch["dist"].idxmin(), "HYDROID"])
    gauge_hydroid = int(gauge_hydroid)
    print(f"  Gauge in segment HYDROID = {gauge_hydroid}")

    # Hash-based topology
    # pyGeoFlood convention: coords[0] = upstream end, coords[-1] = downstream end
    # B is upstream of A if end(B) ≈ start(A) within tolerance
    hids  = seg_net["HYDROID"].astype(int).values
    lines = seg_net.geometry.values

    starts_at: dict = defaultdict(list)
    for i, line in enumerate(lines):
        key = (round(line.coords[0][0] / tol) * tol,
               round(line.coords[0][1] / tol) * tol)
        starts_at[key].append(i)

    downstream: dict = {}
    neighbour_offsets = [(dx, dy) for dx in (-tol, 0, tol) for dy in (-tol, 0, tol)]

    for b_idx, line in enumerate(lines):
        end_x, end_y = line.coords[-1]
        end_key = (round(end_x / tol) * tol, round(end_y / tol) * tol)
        candidates = []
        for dx, dy in neighbour_offsets:
            candidates.extend(starts_at.get((end_key[0] + dx, end_key[1] + dy), []))

        best_a_idx, best_dist = None, float("inf")
        for a_idx in candidates:
            if a_idx == b_idx:
                continue
            sx, sy = lines[a_idx].coords[0]
            d = ((sx - end_x) ** 2 + (sy - end_y) ** 2) ** 0.5
            if d < best_dist and d <= tol * 1.5:
                best_dist, best_a_idx = d, a_idx
        if best_a_idx is not None:
            downstream[int(hids[b_idx])] = int(hids[best_a_idx])

    n_total, n_with_dn = len(hids), len(downstream)
    print(f"  Topology: {n_with_dn}/{n_total} segments have a downstream neighbour")
    print(f"            {n_total - n_with_dn} outlets (no downstream)")

    # Propagate upstream sets
    upstream_of: dict = defaultdict(set)
    for src_h, dst_h in downstream.items():
        cur = dst_h
        while cur is not None:
            upstream_of[cur].add(src_h)
            cur = downstream.get(cur)

    # Cumulative areas
    seg_catch["AreaSqKm"] = seg_catch.geometry.area / 1e6
    area_map = dict(zip(seg_catch["HYDROID"].astype(int), seg_catch["AreaSqKm"].astype(float)))
    cum_area = {
        h: area_map.get(h, 0.0) + sum(area_map.get(u, 0.0) for u in upstream_of[h])
        for h in seg_net["HYDROID"].astype(int)
    }

    A_gauge = cum_area[gauge_hydroid]
    A_total = sum(area_map.values())
    if A_gauge <= 0:
        raise ValueError("Cumulative area at gauge = 0 – check topology.")

    print(f"  Cumulative area at gauge: {A_gauge:.2f} km²")
    print(f"  Sum of local areas:       {A_total:.2f} km²")
    coverage = A_gauge / A_total
    print(f"  Gauge catchment share:    {coverage*100:.1f}% of total network")
    if coverage < 0.5:
        print(f"  ⚠ WARNING: gauge catchment covers only {coverage*100:.1f}% – check topology.")

    n_above = sum(1 for A in cum_area.values() if A > A_gauge + 1e-9)
    if n_above > 0:
        print(f"  ⚠ WARNING: {n_above} segments with A_cum > A_gauge → capped at Q_gauge.")

    # Q per segment
    rows = [
        {"HYDROID": h, "streamflow": hq100_at_gauge * min(A / A_gauge, 1.0) ** scaling_exponent}
        for h, A in cum_area.items()
    ]
    df = pd.DataFrame(rows).sort_values("HYDROID")
    df.to_csv(out_csv_path, index=False)
    print(f"\n  Q per segment saved: {out_csv_path}")
    print(f"  Range: {df['streamflow'].min():.3f} – {df['streamflow'].max():.3f} m³/s")
    return out_csv_path


# ─────────────────────────────────────────────────────────────────────────────
# WORKFLOW
# ─────────────────────────────────────────────────────────────────────────────

def run_pgf_workflow(dem_raw_path: str, resolution_label: str):
    print(f"\n{'='*60}")
    print(f"  Starting pyGeoFlood Workflow QwArea – resolution: {resolution_label}")
    print(f"{'='*60}\n")

    base_dir = OUT_DIR.parent

    subcatch_path, subcatch_path_effective, gauge_path = prepare_catchment(
        catchment_shp=CATCHMENT_SHP, gauge_shp=GAUGE_SHP,
        gauge_id=GAUGE_ID, gauge_id_col=GAUGE_ID_COL,
        catchment_id=CATCHMENT_ID, out_dir=OUT_DIR, base_dir=base_dir,
        use_bbox=USE_BBOX, bbox=BBOX,
    )

    dem_clipped_path = prepare_dem(
        dem_raw_path=dem_raw_path, resolution_label=resolution_label,
        out_dir=OUT_DIR, subcatch_path=subcatch_path,
        use_bbox=USE_BBOX, bbox=BBOX,
    )

    flowline_clipped = prepare_flowline(
        flowline_shp=FLOWLINE_SHP, dem_clipped_path=dem_clipped_path,
        out_dir=OUT_DIR, base_dir=base_dir,
        streamorder_col=STREAMORDER_COL, remove_orders=REMOVE_ORDERS,
    )

    pgf = init_pgf(
        dem_clipped_path=dem_clipped_path, out_dir=OUT_DIR,
        resolution_label=resolution_label,
        subcatch_path_effective=subcatch_path_effective,
        flowline_clipped=flowline_clipped, land_cover_shp=LAND_COVER_SHP,
    )

    print("\n[ X ] Computing HQ100 from gauge data")
    hq100 = compute_hq100_gumbel(
        GAUGE_FILE, COL_DATE, COL_Q, USE_ANNUAL_MAX_DIRECTLY, Q_FOEN,
    )

    print("\n[ X ] Computing uniform depth from precipitation data")
    uniform_depth = get_uniform_depth_from_nc(
        NC, shp_path=subcatch_path_effective,
        return_period=RETURN_PERIOD, probability_index=PROB_IDX,
        uniform_depth_override=UNIFORM_DEPTH_OVERRIDE,
    )

    print(f"\n[ 6 ] Running pyGeoFlood Workflow QwArea")
    run_base_pgf_steps(pgf)

    q_csv = build_streamflow_per_segment(
        pgf=pgf,
        hq100_at_gauge=hq100,
        gauge_shp_path=gauge_path,
        segment_catchments_vector_path=str(pgf.segment_catchments_vector_path),
        segmented_channel_network_path=str(pgf.segmented_channel_network_path),
        out_csv_path=str(OUT_DIR / f"streamflow_per_segment_{resolution_label}.csv"),
        scaling_exponent=SCALING_EXPONENT,
    )

    custom_path_stage = f"{OUT_DIR}/dem_{resolution_label}_flood_stage"
    pgf.calculate_flood_stage(
        custom_streamflow_forecast_path=Path(q_csv),
        custom_path=custom_path_stage,
    )

    custom_path_fim = f"{OUT_DIR}/dem_{resolution_label}_fim"
    pgf.inundate(
        custom_flood_stage=custom_path_stage,
        custom_path=custom_path_fim,
    )

    pgf.fill_spill_merge(uniform_depth=uniform_depth)

    combined_path = merge_fim_fsm(pgf, reproject_fsm=False)

    print_output_files({
        "DEM (clipped)":               dem_clipped_path,
        "Subcatchment":                subcatch_path,
        "Gauge":                       gauge_path,
        "Flowline (clipped)":          str(flowline_clipped) if flowline_clipped else None,
        "Q per segment (CSV)":         str(OUT_DIR / f"streamflow_per_segment_{resolution_label}.csv"),
        "Filtered DEM":                str(pgf.filtered_dem_path),
        "Slope":                       str(pgf.slope_path),
        "Curvature":                   str(pgf.curvature_path),
        "MFD Accumulation":            str(pgf.mfd_fac_path),
        "D8 Flow Direction":           str(pgf.d8_fdr_path),
        "Outlets":                     str(pgf.outlets_path),
        "Basins":                      str(pgf.basins_path),
        "Skeleton":                    str(pgf.combined_skeleton_path),
        "Endpoints":                   str(pgf.endpoints_path),
        "Binary HAND":                 str(pgf.binary_hand_path),
        "Channel Network (shp)":       str(pgf.channel_network_path),
        "Channel Network (raster)":    str(pgf.channel_network_raster_path),
        "HAND":                        str(pgf.hand_path),
        "Segmented Network":           str(pgf.segmented_channel_network_path),
        "Segment Catchments (raster)": str(pgf.segment_catchments_raster_path),
        "Segment Catchments (shp)":    str(pgf.segment_catchments_vector_path),
        "SRC":                         str(pgf.src_path),
        "Flood Stage":                 str(pgf.flood_stage_path),
        "FIM (Inundation)":            str(pgf.fim_path),
        "Dephier (fsm)":               str(pgf.fsm_dephier_path),
        "Labels (fsm)":                str(pgf.fsm_labels_path),
        "Flowdir (fsm)":               str(pgf.fsm_flowdir_path),
        "FIM (fsm)":                   str(pgf.fsm_inundation_path),
        "FIM + FSM (combined)":        combined_path,
    }, resolution_label, OUT_DIR)

    return pgf


if __name__ == "__main__":
    if not Path(DEM).is_file():
        raise FileNotFoundError(f"DEM not found: {DEM}")
    pgf = run_pgf_workflow(DEM, RESOLUTION_LABEL)

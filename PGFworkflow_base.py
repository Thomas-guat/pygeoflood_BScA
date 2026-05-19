"""
PGFworkflow_base.py
============
pyGeoFlood Workflow – Standard
  • Channel network extracted internally via cost function
  • Discharge from Gumbel fit of CAMELS-CH gauge data (HQ100)
  • Uniform depth from MeteoSwiss NetCDF (100-year return period)
"""

from pathlib import Path
from pygeoflood import pyGeoFlood

from pgf_utils import (
    prepare_catchment, prepare_dem, prepare_flowline, init_pgf,
    run_base_pgf_steps, compute_hq100_gumbel, get_uniform_depth_from_nc,
    merge_fim_fsm, print_output_files,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION – EDIT HERE
# ─────────────────────────────────────────────────────────────────────────────
CATCHMENT_ID            = "2044"
RESOLUTION              = "_2_"          # "_2_" | "_0.5_"
RESOLUTION_LABEL        = "2m"           # "2m"  | "0.5m"
RAINFALL_DURATION       = "60-minute"    # "2-minute" | "5-minute | "10-minute" | "60-minute" | "180-minute" 
                                         # "6-hour"   | "12-hour" | "24-hour"   | "48-hour"   | "72-hour"

_DIR                    = f"Catchment_{CATCHMENT_ID}" 
CATCHMENT_SHP           = "Input_for_PGF/camels_ch/catchment_delineations/CAMELS_CH_sub_catchments.shp"
GAUGE_SHP               = "Input_for_PGF/camels_ch/catchment_delineations/CAMELS_CH_gauging_stations.shp"
FLOWLINE_SHP            = "Input_for_PGF/FLOZ_LV95/LV95/FLOZ.shp"
LAND_COVER_SHP          = "Input_for_PGF/TLM_BB/TLMswissTLM3D_BODENBEDECKUNG_OST.shp" # change _OST / _WEST to where the catchment is located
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

USE_BBOX = True                          # True: run PGF on bbox only | False: full catchment
BBOX = {
    "xmin": 2_723_500,
    "xmax": 2_729_000,
    "ymin": 1_267_000,
    "ymax": 1_272_000,
}

OUT_DIR  = Path(_DIR) / RESOLUTION_LABEL
OUT_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# WORKFLOW
# ─────────────────────────────────────────────────────────────────────────────

def run_pgf_workflow(dem_raw_path: str, resolution_label: str):
    print(f"\n{'='*60}")
    print(f"  Starting pyGeoFlood Workflow V2 – resolution: {resolution_label}")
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

    print(f"\n[ X ] Running pyGeoFlood Workflow")
    run_base_pgf_steps(pgf)
    pgf.calculate_flood_stage(custom_Q=hq100)
    pgf.inundate()
    pgf.fill_spill_merge(uniform_depth=uniform_depth)

    combined_path = merge_fim_fsm(pgf, reproject_fsm=True)

    print_output_files({
        "DEM (clipped)":               dem_clipped_path,
        "Subcatchment":                subcatch_path,
        "Gauge":                       gauge_path,
        "Flowline (clipped)":          str(flowline_clipped) if flowline_clipped else None,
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

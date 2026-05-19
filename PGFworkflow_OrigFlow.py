"""
PGFworkflow_OrigFlow.py
===========================
pyGeoFlood Workflow V3 – Original Flowlines as Channel Network
  • pgf.extract_channel_network() is NOT called
  • The clipped FLOWLINE_SHP is set directly as the channel network
    (rasterised + copied as vector), bypassing the internal cost-function extraction
  • Discharge from Gumbel fit of CAMELS-CH gauge data (HQ100)
  • Uniform depth from MeteoSwiss NetCDF (100-year return period)
"""

import shutil
import geopandas as gpd
import rasterio as rio
from rasterio.features import rasterize
from pathlib import Path
from pygeoflood import pyGeoFlood

from pgf_utils import (
    prepare_catchment, prepare_dem, prepare_flowline, init_pgf,
    compute_hq100_gumbel, get_uniform_depth_from_nc,
    merge_fim_fsm, print_output_files,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION – EDIT HERE
# ─────────────────────────────────────────────────────────────────────────────
CATCHMENT_ID            = "2327"
RESOLUTION              = "_2_"          # "_2_" | "_0.5_"
RESOLUTION_LABEL        = "2m"           # "2m"  | "0.5m"
RAINFALL_DURATION       = "60-minute"    # "2-minute" | ... | "72-hour"

_DIR                    = f"Catchment_{CATCHMENT_ID}_V6_flowlinesfromVECTOR25"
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

USE_BBOX = False                         # True: run PGF on bbox only | False: full catchment
BBOX = {
    "xmin": 2_770_000,
    "xmax": 2_772_500,
    "ymin": 1_182_500,
    "ymax": 1_185_500,
}

OUT_DIR  = Path(_DIR) / RESOLUTION_LABEL
OUT_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# V3 core function: set flowline directly as channel network
# ─────────────────────────────────────────────────────────────────────────────

def flowline_as_channel_network(pgf: pyGeoFlood, flowline_path: str) -> None:
    """
    Set the clipped flowline shapefile directly as the channel network,
    instead of calling pgf.extract_channel_network().

    Rasterises the flowlines onto the DEM grid and sets:
      - pgf.channel_network_raster_path
      - pgf.channel_network_path
    """
    print("   [V3] Rasterising flowlines as channel network ...")

    with rio.open(pgf.dem_path) as dem_src:
        meta = dem_src.meta.copy()
        transform = dem_src.transform
        shape = (dem_src.height, dem_src.width)

    gdf = gpd.read_file(flowline_path)
    geoms = [(geom, 1) for geom in gdf.geometry if geom is not None]
    channel_raster = rasterize(
        geoms,
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=True,
    )

    raster_path = pgf.project_dir / f"{Path(pgf.dem_path).stem}_channel_network.tif"
    meta.update({"dtype": "uint8", "nodata": 0, "compress": "lzw"})
    with rio.open(str(raster_path), "w", **meta) as dst:
        dst.write(channel_raster, 1)
    pgf.channel_network_raster_path = raster_path
    print(f"   Channel network raster: {raster_path}")

    vector_path = pgf.project_dir / f"{Path(pgf.dem_path).stem}_channel_network.shp"
    shutil.copy(flowline_path, str(vector_path))
    for ext in [".dbf", ".prj", ".shx", ".cpg"]:
        src_ext = Path(flowline_path).with_suffix(ext)
        if src_ext.exists():
            shutil.copy(str(src_ext), str(vector_path.with_suffix(ext)))
    pgf.channel_network_path = vector_path
    print(f"   Channel network vector: {vector_path}")


# ─────────────────────────────────────────────────────────────────────────────
# WORKFLOW
# ─────────────────────────────────────────────────────────────────────────────

def run_pgf_workflow(dem_raw_path: str, resolution_label: str):
    print(f"\n{'='*60}")
    print(f"  Starting pyGeoFlood Workflow V3 (Original Flowlines) – {resolution_label}")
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

    # require_flowline=True: V3 requires a flowline shapefile
    flowline_clipped = prepare_flowline(
        flowline_shp=FLOWLINE_SHP, dem_clipped_path=dem_clipped_path,
        out_dir=OUT_DIR, base_dir=base_dir,
        streamorder_col=STREAMORDER_COL, remove_orders=REMOVE_ORDERS,
        require_flowline=True,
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

    print(f"\n[ 6 ] Running pyGeoFlood Workflow V3 (Original Flowlines)")
    pgf.apply_nonlinear_filter()
    pgf.calculate_slope()
    pgf.calculate_curvature()
    pgf.fill_depressions()
    pgf.calculate_mfd_flow_accumulation()
    pgf.calculate_d8_flow_direction()
    pgf.find_outlets()
    pgf.delineate_basins()
    pgf.define_skeleton()
    pgf.find_endpoints()
    pgf.calculate_binary_hand()

    # V3 core step: skip extract_channel_network(), use original flowlines instead
    flowline_as_channel_network(pgf, flowline_clipped)

    pgf.calculate_hand()
    pgf.segment_channel_network()
    pgf.delineate_segment_catchments()
    pgf.vectorize_segment_catchments()
    pgf.calculate_src()
    pgf.calculate_flood_stage(custom_Q=hq100)
    pgf.inundate()
    pgf.fill_spill_merge(uniform_depth=uniform_depth)

    combined_path = merge_fim_fsm(pgf, reproject_fsm=True)

    print_output_files({
        "DEM (clipped)":                dem_clipped_path,
        "Subcatchment":                 subcatch_path,
        "Gauge":                        gauge_path,
        "Flowline (clipped)":           str(flowline_clipped),
        "Filtered DEM":                 str(pgf.filtered_dem_path),
        "Slope":                        str(pgf.slope_path),
        "Curvature":                    str(pgf.curvature_path),
        "MFD Accumulation":             str(pgf.mfd_fac_path),
        "D8 Flow Direction":            str(pgf.d8_fdr_path),
        "Outlets":                      str(pgf.outlets_path),
        "Basins":                       str(pgf.basins_path),
        "Skeleton":                     str(pgf.combined_skeleton_path),
        "Endpoints":                    str(pgf.endpoints_path),
        "Binary HAND":                  str(pgf.binary_hand_path),
        "Channel Network (shp)  [V3]":  str(pgf.channel_network_path),
        "Channel Network (raster)[V3]": str(pgf.channel_network_raster_path),
        "HAND":                         str(pgf.hand_path),
        "Segmented Network":            str(pgf.segmented_channel_network_path),
        "Segment Catchments (raster)":  str(pgf.segment_catchments_raster_path),
        "Segment Catchments (shp)":     str(pgf.segment_catchments_vector_path),
        "SRC":                          str(pgf.src_path),
        "Flood Stage":                  str(pgf.flood_stage_path),
        "FIM (Inundation)":             str(pgf.fim_path),
        "Dephier (fsm)":                str(pgf.fsm_dephier_path),
        "Labels (fsm)":                 str(pgf.fsm_labels_path),
        "Flowdir (fsm)":                str(pgf.fsm_flowdir_path),
        "FIM (fsm)":                    str(pgf.fsm_inundation_path),
        "FIM + FSM (combined)":         combined_path,
    }, resolution_label, OUT_DIR)

    return pgf


if __name__ == "__main__":
    if not Path(DEM).is_file():
        raise FileNotFoundError(f"DEM not found: {DEM}")
    pgf = run_pgf_workflow(DEM, RESOLUTION_LABEL)

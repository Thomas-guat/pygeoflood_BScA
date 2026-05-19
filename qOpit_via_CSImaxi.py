"""
qOpit_via_CSImaxi.py
==========================
PyGeoFlood vs. Official Hazard Map (HQ100) – Q Optimisation via CSI Maximisation

Steps:
  1.  List GDB layers  →  identify the correct layer
  2.  Load initial PGF FIM (defines the target grid)
  3.  Create catchment + buffer
  4.  Load hazard map from GDB(s), clip, and rasterise
  5.  Clip initial PGF FIM to buffer
  6.  Q optimisation: find best custom_Q by maximising CSI
  7.  Re-run PyGeoFlood with the optimal Q
  8.  Resample both rasters to a common grid
  9.  Build 3-zone comparison + save as GeoTIFF, Shapefile, and PNG
  10. Print area statistics and generate zoomed map cutouts

Adjust the paths in the CONFIGURATION block below.
"""

import warnings
warnings.filterwarnings("ignore")

import rasterio as rio
import geopandas as gpd
from pathlib import Path
from pygeoflood import pyGeoFlood

from q_optimize import optimize_Q
from gkoa_utils import (
    list_gdb_layers,
    load_hazard_map,
    clip_raster_to_polygon,
    vector_to_raster,
    resample_to_reference,
    create_comparison_map,
    print_stats,
    export_raster_png,
    plot_zoomed_lv95,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION – EDIT HERE
# ─────────────────────────────────────────────────────────────────────────────
CATCHMENT_ID     = "2044"
RESOLUTION_LABEL = "2m"       # "2m" | "0.5m"
FIM_VARIANT      = "combined"   # "fim" | "fsm_inundation" | "combined"

GDB_FOLDER = "Gefaehrdungskarten/"          # folder containing all .gdb files
GDB_PATHS  = sorted(Path(GDB_FOLDER).glob("*.gdb"))

# ─── Internal path construction ──────────────────────────────────────────────
_DIR          = f"Catchment_{CATCHMENT_ID}_V4_qOpti"
GDB_LAYER     = ""                           # leave empty for auto-detection
CATCHMENT_SHP = f"{_DIR}/subcatchment_{CATCHMENT_ID}.shp"
DEFAULT_DEM   = f"{_DIR}/{RESOLUTION_LABEL}/dem_{RESOLUTION_LABEL}"

_fim_suffix = {"fim": "_bbox_fim", "fsm_inundation": "_bbox_fsm_inundation",
               "combined": "_bbox_combined_inundation"}
PGF_FIM_TIF       = f"{DEFAULT_DEM}{_fim_suffix[FIM_VARIANT]}.tif"

PGF_SRC_CSV       = f"{DEFAULT_DEM}_bbox_src.csv"
PGF_SEG_CATCH_TIF = f"{DEFAULT_DEM}_bbox_segment_catchments.tif"
PGF_HAND_TIF      = f"{DEFAULT_DEM}_bbox_HAND.tif"

# Pluvial FIM (fill_spill_merge) – optionally merged as a fixed background
# during Q optimisation
PGF_PLUVIAL_TIF = f"{DEFAULT_DEM}_bbox_fsm_inundation.tif"

OUTPUT_DIR    = (f"{_DIR}/{RESOLUTION_LABEL}/"
                 f"MapCompare_{CATCHMENT_ID}_{RESOLUTION_LABEL}/{FIM_VARIANT}")
SATELLITE_TIF = f"{_DIR}/swissimage_merged.tif"   # set to None to disable

BUFFER_M = 500      # catchment buffer width [m]

# ─── Q optimisation ──────────────────────────────────────────────────────────
ENABLE_Q_OPTIMIZATION  = True      # set False to skip optimisation
Q_MIN                  = 1.0       # search range lower bound [m³/s]
Q_MAX                  = 1000.0    # search range upper bound [m³/s]
Q_COARSE_POINTS        = 7         # number of coarse grid points (log-spaced)
Q_BRENT_XATOL          = 1.0       # Brent tolerance [m³/s]
Q_BRENT_MAXITER        = 15        # max Brent iterations
Q_PGF_THRESHOLD        = 0.0       # depth threshold for PGF mask [m]
Q_REF_THRESHOLD        = 0.0       # depth threshold for reference mask [m]

# Include pluvial FIM in optimisation?
# True  → optimise CSI(fluvial(Q) ∪ pluvial_fixed, hazard_map)
# False → optimise CSI(fluvial(Q),                 hazard_map)
if FIM_VARIANT == "combined":
    INCLUDE_PLUVIAL_IN_OPT = True
elif FIM_VARIANT == "fim":
    INCLUDE_PLUVIAL_IN_OPT = False
Q_PLUVIAL_THRESHOLD    = 0.0       # depth threshold for pluvial mask [m]

# Zoom regions in LV95 (EPSG:2056) – set all coordinates to 0 to skip
ZOOM_REGIONS = [
    {
        "name":  "area_1",
        "xmin":  0,           # e.g. 2_770_000
        "xmax":  0,
        "ymin":  0,
        "ymax":  0,
        "title": "Zoom: Area 1",
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# WORKFLOW
# ─────────────────────────────────────────────────────────────────────────────

def main():
    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    # ── 1. List GDB layers ───────────────────────────────────────────────────
    print("\n[1/9] Listing GDB layers ...")
    first_gdb = next((p for p in GDB_PATHS if Path(str(p)).exists()), None)
    if first_gdb is None:
        raise ValueError(f"No GDB found in: {GDB_FOLDER}")
    list_gdb_layers(str(first_gdb))
    print(f"  GDB files in folder: {len(GDB_PATHS)}")

    # ── 2. Initial PGF FIM (defines target grid) ─────────────────────────────
    pgf_fim = PGF_FIM_TIF
    print(f"\n[2/9] Initial FIM raster (grid definition): {pgf_fim}")
    if not Path(pgf_fim).exists():
        raise ValueError(
            f"Initial FIM raster not found: {pgf_fim}\n"
            f"→ Please run a PyGeoFlood workflow first (any Q) "
            f"to create the target grid."
        )

    # ── 3. Create catchment + buffer ─────────────────────────────────────────
    print("\n[3/9] Creating catchment + buffer ...")
    catchment = gpd.read_file(CATCHMENT_SHP)
    catchment_buf = catchment.copy()
    if catchment_buf.crs.is_geographic:
        catchment_buf = catchment_buf.to_crs(epsg=3034)
    catchment_buf["geometry"] = catchment_buf.geometry.buffer(BUFFER_M)
    buf_shp = str(out / "catchment_buffer_500m.shp")
    catchment_buf.to_file(buf_shp)
    print(f"  Buffer shapefile → {buf_shp}")

    # ── 4. Load hazard map from GDB(s) ────────────────────────────────────────
    print(f"\n[4/9] Loading hazard map from {len(GDB_PATHS)} GDB file(s) ...")
    hazard_clipped, hazard_clipped_shp = load_hazard_map(
        gdb_paths=GDB_PATHS,
        catchment_buf=catchment_buf,
        out_dir=out,
        gdb_layer=GDB_LAYER,
    )

    # Rasterise hazard map onto PGF grid
    hazard_tif_raw = str(out / "hazard_map_raster_raw.tif")
    vector_to_raster(hazard_clipped, pgf_fim, hazard_tif_raw,
                     depth_field="depth", burn_value=1.0)
    export_raster_png(hazard_tif_raw, str(out / "hazard_map_raster_raw.png"),
                      "Hazard map rasterised (raw)", cmap="Reds")

    # ── 5. Clip initial PGF FIM to buffer ────────────────────────────────────
    print("\n[5/9] Clipping initial PGF FIM to buffer ...")
    pgf_fim_clipped = str(out / "pgf_fim_clipped.tif")
    clip_raster_to_polygon(
        pgf_fim,
        catchment_buf.to_crs(rio.open(pgf_fim).crs),
        pgf_fim_clipped,
    )
    export_raster_png(pgf_fim_clipped, str(out / "pgf_fim_clipped.png"),
                      "PyGeoFlood FIM (clipped, initial)", cmap="Blues")

    # ── 6. Q optimisation ────────────────────────────────────────────────────
    if ENABLE_Q_OPTIMIZATION:
        print(f"\n[6/9] Q optimisation via CSI maximisation ...")

        pgf_instance = pyGeoFlood(dem_path=f"{DEFAULT_DEM}.tif")
        paths = {
            "src":       PGF_SRC_CSV,
            "hand":      PGF_HAND_TIF,
            "seg_catch": PGF_SEG_CATCH_TIF,
        }

        pluvial_path = None
        if INCLUDE_PLUVIAL_IN_OPT:
            if Path(PGF_PLUVIAL_TIF).exists():
                pluvial_path = PGF_PLUVIAL_TIF
                print(f"  Pluvial FIM included in optimisation: {pluvial_path}")
            else:
                print(f"  ⚠  Pluvial FIM not found ({PGF_PLUVIAL_TIF}). "
                      f"Optimising on fluvial component only.")

        best_Q, history = optimize_Q(
            pgf=pgf_instance,
            ref_inundation_tif=hazard_tif_raw,
            pgf_fim_reference_grid=pgf_fim_clipped,
            paths=paths,
            output_dir=OUTPUT_DIR,
            q_min=Q_MIN,
            q_max=Q_MAX,
            coarse_points=Q_COARSE_POINTS,
            brent_xatol=Q_BRENT_XATOL,
            brent_maxiter=Q_BRENT_MAXITER,
            pgf_threshold=Q_PGF_THRESHOLD,
            ref_threshold=Q_REF_THRESHOLD,
            pluvial_fim_tif=pluvial_path,
            pluvial_threshold=Q_PLUVIAL_THRESHOLD,
        )

        # Final run with the optimal Q
        print(f"\n  Final PyGeoFlood run with Q* = {best_Q:.2f} m³/s ...")
        opt_stage_path = f"{DEFAULT_DEM}_bbox_optQ"
        opt_fim_base   = f"{DEFAULT_DEM}_bbox_optQ_fim"

        pgf_instance.calculate_flood_stage(
            custom_src=PGF_SRC_CSV,
            custom_path=opt_stage_path,
            custom_Q=best_Q,
        )
        pgf_instance.inundate(
            custom_hand=PGF_HAND_TIF,
            custom_flood_stage=opt_stage_path,
            custom_segment_catchments_raster=PGF_SEG_CATCH_TIF,
            custom_path=opt_fim_base,
        )

        pgf_fim_optimal = f"{opt_fim_base}.tif"

        # Clip optimal FIM to buffer (replaces the initial one)
        print("\n  Clipping optimal FIM to buffer ...")
        pgf_fim_clipped = str(out / "pgf_fim_optQ_clipped.tif")
        clip_raster_to_polygon(
            pgf_fim_optimal,
            catchment_buf.to_crs(rio.open(pgf_fim_optimal).crs),
            pgf_fim_clipped,
        )
        export_raster_png(pgf_fim_clipped, str(out / "pgf_fim_optQ_clipped.png"),
                          f"PyGeoFlood FIM (Q*={best_Q:.1f} m³/s)", cmap="Blues")
    else:
        print(f"\n[6/9] Q optimisation disabled (ENABLE_Q_OPTIMIZATION=False)")
        best_Q = None

    # ── 7. Resample to common grid ────────────────────────────────────────────
    print("\n[7/9] Resampling to common grid (PGF reference) ...")
    hazard_tif_resampled = str(out / "hazard_map_resampled.tif")
    resample_to_reference(hazard_tif_raw, pgf_fim_clipped, hazard_tif_resampled)
    export_raster_png(hazard_tif_resampled, str(out / "hazard_map_resampled.png"),
                      "Hazard map resampled (on PGF grid)", cmap="Reds")

    # ── 8. 3-zone comparison ──────────────────────────────────────────────────
    print("\n[8/9] Building 3-zone comparison ...")
    comparison_tif = str(out / "comparison_zones.tif")
    comparison_shp = str(out / "comparison_zones.shp")
    comparison_png = str(out / "comparison_map.png")

    stats, _ = create_comparison_map(
        pgf_tif=pgf_fim_clipped,
        ref_tif=hazard_tif_resampled,
        output_tif=comparison_tif,
        output_shp=comparison_shp,
        output_png=comparison_png,
        satellite_tif=SATELLITE_TIF if Path(SATELLITE_TIF).exists() else None,
    )

    print_stats(stats)
    if best_Q is not None:
        print(f"  Optimal Q used: {best_Q:.2f} m³/s\n")

    # ── 9. Zoomed map cutouts ─────────────────────────────────────────────────
    print("\n[9/9] Generating zoom maps ...")
    with rio.open(comparison_tif) as r:
        print(f"  Comparison raster bounds: {r.bounds}, CRS: {r.crs}")
    plot_zoomed_lv95(
        comparison_tif, OUTPUT_DIR, ZOOM_REGIONS,
        satellite_tif=SATELLITE_TIF if Path(SATELLITE_TIF).exists() else None,
        stats=stats,
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("OUTPUT FILES")
    print(f"{'='*60}")
    files = {
        "Buffer shapefile":             buf_shp,
        "Hazard map clipped (shp)":     hazard_clipped_shp,
        "Hazard map rasterised":        hazard_tif_resampled,
        "Hazard map rasterised (PNG)":  str(out / "hazard_map_resampled.png"),
        "PGF FIM clipped":              pgf_fim_clipped,
        "Comparison GeoTIFF":           comparison_tif,
        "Comparison shapefile":         comparison_shp,
        "Comparison map (PNG)":         comparison_png,
    }
    if ENABLE_Q_OPTIMIZATION:
        files["Q optimisation plot"] = str(out / "q_optimization_curve.png")
        files["Q optimisation CSV"]  = str(out / "q_optimization_history.csv")
    for name, path in files.items():
        print(f"  {name:<35}  {path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

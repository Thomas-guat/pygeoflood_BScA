"""
PGFvsHazardMap.py
====================
PyGeoFlood vs. Official Hazard Map (HQ100) – Comparison Workflow V3

Steps:
  1. List GDB layers  →  identify the correct layer
  2. Create catchment + buffer
  3. Load hazard map from GDB(s) and clip to catchment
  4. Rasterise hazard map onto PGF grid
  5. Clip PGF FIM to buffer
  6. Resample both rasters to a common grid
  7. Build 3-zone comparison + save as GeoTIFF, Shapefile, and PNG
  8. Print area statistics and performance metrics
  9. (Optional) Generate zoomed map cutouts

Adjust the paths in the CONFIGURATION block below.
"""

import warnings
warnings.filterwarnings("ignore")

import rasterio as rio
import geopandas as gpd
from pathlib import Path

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
CATCHMENT_ID     = "2327"
RESOLUTION_LABEL = "2m"            # "2m" | "0.5m"
FIM_VARIANT      = "fsm_inundation"  # "fim" | "fsm_inundation" | "combined"

GDB_FOLDER = "Gefaehrdungskarten/"          # folder containing all .gdb files
GDB_PATHS  = sorted(Path(GDB_FOLDER).glob("*.gdb"))

# ─── Internal path construction ──────────────────────────────────────────────
_DIR           = f"Catchment_{CATCHMENT_ID}"
GDB_LAYER      = ""                          # leave empty for auto-detection
CATCHMENT_SHP  = f"{_DIR}/subcatchment_{CATCHMENT_ID}.shp"
DEFAULT_DEM    = f"{_DIR}/{RESOLUTION_LABEL}/dem_{RESOLUTION_LABEL}"
                 # add _bbox to DEFAULT_DEM stem if a bbox run was used

_fim_suffix = {"fim": "_fim", "fsm_inundation": "_fsm_inundation",
               "combined": "_combined_inundation"}
PGF_FIM_TIF    = f"{DEFAULT_DEM}{_fim_suffix[FIM_VARIANT]}.tif"

OUTPUT_DIR     = (f"{_DIR}/{RESOLUTION_LABEL}/"
                  f"MapCompare_{CATCHMENT_ID}_{RESOLUTION_LABEL}/{FIM_VARIANT}_UG")
SATELLITE_TIF  = f"{_DIR}/swissimage_merged.tif"   # set to None to disable satellite background

BUFFER_M = 500      # catchment buffer width [m]

# Zoom regions in LV95 (EPSG:2056) – set all coordinates to 0 to skip a region
ZOOM_REGIONS = [
    {
        "name":  "area_1",
        "xmin":  0,           # e.g. 2_700_000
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
    print("\n[1/7] Listing GDB layers ...")
    first_gdb = next((p for p in GDB_PATHS if Path(str(p)).exists()), None)
    if first_gdb is None:
        raise ValueError(f"No GDB found in: {GDB_FOLDER}")
    list_gdb_layers(str(first_gdb))
    print(f"  GDB files in folder: {len(GDB_PATHS)}")

    # ── 2. Use existing FIM raster ───────────────────────────────────────────
    pgf_fim = PGF_FIM_TIF
    print(f"\n[2/7] Using existing FIM raster: {pgf_fim}")

    # ── 3. Create catchment + buffer ─────────────────────────────────────────
    print("\n[3/7] Creating catchment + buffer ...")
    catchment = gpd.read_file(CATCHMENT_SHP)
    catchment_buf = catchment.copy()
    if catchment_buf.crs.is_geographic:
        catchment_buf = catchment_buf.to_crs(epsg=3034)
    catchment_buf["geometry"] = catchment_buf.geometry.buffer(BUFFER_M)
    buf_shp = str(out / "catchment_buffer_500m.shp")
    catchment_buf.to_file(buf_shp)
    print(f"  Buffer shapefile → {buf_shp}")

    # ── 4. Load hazard map from GDB(s) ────────────────────────────────────────
    print(f"\n[4/7] Loading hazard map from {len(GDB_PATHS)} GDB file(s) ...")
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

    # ── 5. Clip PGF FIM to buffer ─────────────────────────────────────────────
    print("\n[5/7] Clipping PGF FIM to buffer ...")
    pgf_fim_clipped = str(out / "pgf_fim_clipped.tif")
    clip_raster_to_polygon(
        pgf_fim,
        catchment_buf.to_crs(rio.open(pgf_fim).crs),
        pgf_fim_clipped,
    )
    export_raster_png(pgf_fim_clipped, str(out / "pgf_fim_clipped.png"),
                      "PyGeoFlood FIM (clipped)", cmap="Blues")

    # ── 6. Resample to common grid ────────────────────────────────────────────
    print("\n[6/7] Resampling to common grid (PGF reference) ...")
    hazard_tif_resampled = str(out / "hazard_map_resampled.tif")
    resample_to_reference(hazard_tif_raw, pgf_fim_clipped, hazard_tif_resampled)
    export_raster_png(hazard_tif_resampled, str(out / "hazard_map_resampled.png"),
                      "Hazard map resampled (on PGF grid)", cmap="Reds")

    # ── 7. 3-zone comparison ──────────────────────────────────────────────────
    print("\n[7/7] Building 3-zone comparison ...")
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

    # ── 8. Zoomed map cutouts ─────────────────────────────────────────────────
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
        "Buffer shapefile":          buf_shp,
        "Hazard map clipped (shp)":  hazard_clipped_shp,
        "Hazard map rasterised":     hazard_tif_resampled,
        "Hazard map rasterised (PNG)": str(out / "hazard_map_resampled.png"),
        "PGF FIM clipped":           pgf_fim_clipped,
        "PGF FIM clipped (PNG)":     str(out / "pgf_fim_clipped.png"),
        "Comparison GeoTIFF":        comparison_tif,
        "Comparison shapefile":      comparison_shp,
        "Comparison map (PNG)":      comparison_png,
    }
    for name, path in files.items():
        print(f"  {name:<35}  {path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

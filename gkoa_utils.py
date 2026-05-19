"""
gkoa_utils.py
=============
Shared utility functions for PyGeoFlood vs. hazard map comparison workflows
and result visualisation.

Contains:
  - list_gdb_layers          – List all layers in a GDB file
  - auto_select_flood_layer  – Automatically identify the HQ100 layer in a GDB
  - load_hazard_map          – Load and clip hazard map from one or more GDB files
  - read_satellite_rgb       – Read a satellite image via memory-efficient window read
  - reproject_to_lv95        – Reproject a raster array to LV95 (EPSG:2056) if needed
  - tile_from_lv95           – Extract a pixel tile from an LV95 array by coordinates
  - clip_raster_to_polygon   – Clip a raster to a GeoDataFrame geometry
  - vector_to_raster         – Burn a vector GeoDataFrame onto a raster grid
  - resample_to_reference    – Resample a raster to match a reference grid
  - create_comparison_map    – Build the 3-zone comparison raster + stats
  - print_stats              – Print area statistics and performance metrics
  - export_raster_png        – Export a single raster band as a quick-check PNG
  - plot_zoomed_lv95         – Create zoomed PNG map cutouts by LV95 coordinates
                               (comparison raster version, 3-zone colour scheme)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import geopandas as gpd
import pandas as pd
import rasterio as rio
from rasterio.mask import mask as rio_mask
from rasterio.warp import reproject, Resampling, calculate_default_transform
from rasterio.features import shapes
from rasterio.windows import from_bounds as window_from_bounds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker
from pathlib import Path
import fiona


# ─────────────────────────────────────────────────────────────────────────────
# GDB / hazard map functions
# ─────────────────────────────────────────────────────────────────────────────

def list_gdb_layers(gdb_path: str) -> list[str]:
    """List all layers in a GDB file and print a summary."""
    layers = fiona.listlayers(gdb_path)
    print(f"\n{'='*60}")
    print(f"Layers in {Path(gdb_path).name}:")
    for i, lyr in enumerate(layers):
        with fiona.open(gdb_path, layer=lyr) as src:
            geom_type = src.schema["geometry"]
            count = len(src)
        print(f"  [{i:2d}]  {lyr:<45}  {geom_type}  ({count} features)")
    print(f"{'='*60}\n")
    return layers


def auto_select_flood_layer(gdb_path: str) -> str:
    """
    Attempt to automatically identify the HQ100 flood layer in a GDB.
    Searches for keywords in layer names; falls back to the first polygon layer.
    """
    layers = fiona.listlayers(gdb_path)
    keywords = ["hq100", "100", "ueberflut", "inund", "flood", "gefaehr",
                "hochwasser", "tiefe", "depth"]
    for lyr in layers:
        if any(kw in lyr.lower() for kw in keywords):
            print(f"  → Auto-selected layer: '{lyr}'")
            return lyr
    # Fallback: first polygon layer
    for lyr in layers:
        with fiona.open(gdb_path, layer=lyr) as src:
            if "Polygon" in src.schema["geometry"] or "polygon" in src.schema["geometry"]:
                print(f"  → Fallback layer (first polygon): '{lyr}'")
                return lyr
    raise ValueError("No suitable layer found. Please set GDB_LAYER manually.")


def load_hazard_map(
    gdb_paths: list,
    catchment_buf: gpd.GeoDataFrame,
    out_dir: Path,
    gdb_layer: str = "",
    depth_col_lower: str = "UE_Tiefe_UG",
    depth_col_upper: str = "UE_Tiefe_OG",
    depth_field: str = "depth",
) -> tuple[gpd.GeoDataFrame, str]:
    """
    Load the hazard map from one or more GDB files, clip to the catchment buffer,
    and compute the depth field.

    Parameters
    ----------
    gdb_paths       : List of GDB paths to load from
    catchment_buf   : Buffered catchment GeoDataFrame (used for clipping)
    out_dir         : Output directory for the clipped shapefile
    gdb_layer       : Layer name to read; if empty, auto-selected per GDB
    depth_col_lower : Column name for the lower depth bound (default: 'UE_Tiefe_UG')
    depth_col_upper : Column name for the upper depth bound (default: 'UE_Tiefe_OG')
    depth_field     : Name of the computed depth output column (default: 'depth')

    Returns
    -------
    (hazard_clipped GeoDataFrame, clipped_shapefile_path)
    """
    bbox = tuple(catchment_buf.to_crs(epsg=2056).total_bounds)
    gdfs = []

    for gdb in gdb_paths:
        if not Path(str(gdb)).exists():
            print(f"  WARNING: GDB not found, skipping: {gdb}")
            continue

        layer_this = gdb_layer if gdb_layer else auto_select_flood_layer(str(gdb))

        try:
            gdf_part = gpd.read_file(str(gdb), layer=layer_this, bbox=bbox)
        except Exception as e:
            print(f"  WARNING: {Path(str(gdb)).name} skipped: {e}")
            continue

        print(f"  {Path(str(gdb)).name}: {len(gdf_part)} features within buffer bbox")
        if len(gdf_part) == 0:
            print(f"    → outside catchment, skipping")
            continue
        gdfs.append(gdf_part)

    if not gdfs:
        raise ValueError(
            "No features found in any GDB.\n"
            f"→ Catchment bbox (LV95): {bbox}"
        )

    hazard_gdf = gpd.GeoDataFrame(
        pd.concat(gdfs, ignore_index=True),
        geometry="geometry",
        crs=gdfs[0].crs,
    )

    # Precise clip to catchment + buffer geometry
    clip_mask = catchment_buf.to_crs(hazard_gdf.crs)
    hazard_clipped = gpd.clip(hazard_gdf, clip_mask)
    print(f"  Features after clip: {len(hazard_clipped)}")

    clipped_shp = str(out_dir / "hazard_map_clipped.shp")
    hazard_clipped.to_file(clipped_shp)
    print(f"  Clipped shapefile → {clipped_shp}")

    # Compute depth field from lower/upper bounds
    if depth_col_lower in hazard_clipped.columns and depth_col_upper in hazard_clipped.columns:
        hazard_clipped = hazard_clipped.copy()
        hazard_clipped[depth_field] = hazard_clipped[depth_col_lower]
        print(f"  Depth field '{depth_field}' = '{depth_col_lower}'")
        # To use the mean instead: uncomment the line below
        # hazard_clipped[depth_field] = (hazard_clipped[depth_col_lower] + hazard_clipped[depth_col_upper]) / 2.0
    else:
        missing = [c for c in [depth_col_lower, depth_col_upper] if c not in hazard_clipped.columns]
        raise ValueError(
            f"Expected columns not found: {missing}\n"
            f"Available columns: {list(hazard_clipped.columns)}"
        )

    return hazard_clipped, clipped_shp


# ─────────────────────────────────────────────────────────────────────────────
# Satellite image
# ─────────────────────────────────────────────────────────────────────────────

def read_satellite_rgb(sat_path, ref_profile, catchment_gdf=None):
    """
    Read an RGB satellite image memory-efficiently via window read.

    Steps:
      1. Reads only the bounding box of ref_profile (no full RAM load)
      2. Reprojects to ref_profile CRS if needed
      3. Optional catchment clip as numpy mask
      4. Normalises to uint8 (2–98 percentile per band)

    Parameters
    ----------
    sat_path      : Path to the satellite GeoTIFF (str or None)
    ref_profile   : Rasterio profile dict with keys 'crs', 'transform',
                    'width', 'height'  – defines the target extent and CRS
    catchment_gdf : Optional GeoDataFrame; pixels outside it are set to 0

    Returns
    -------
    (rgb_hwc, extent) where rgb_hwc is (H, W, 3) uint8 and
    extent = (xmin, xmax, ymin, ymax) in the target CRS,
    or (None, None) if the file is not found.
    """
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    from rasterio.warp import transform_bounds
    from rasterio.enums import Resampling as RSEnum

    if sat_path is None or not Path(sat_path).is_file():
        if sat_path is not None:
            print(f"  [SKIP] Satellite image not found: {sat_path}")
        return None, None

    t = ref_profile["transform"]
    w_px, h_px = ref_profile["width"], ref_profile["height"]
    target_crs = ref_profile["crs"]
    xmin_t = t.c
    ymax_t = t.f
    xmax_t = t.c + t.a * w_px
    ymin_t = t.f + t.e * h_px

    with rio.open(sat_path) as src:
        src_crs = src.crs
        xmin_s, ymin_s, xmax_s, ymax_s = transform_bounds(
            target_crs, src_crs, xmin_t, ymin_t, xmax_t, ymax_t
        )
        win = window_from_bounds(xmin_s, ymin_s, xmax_s, ymax_s, src.transform)
        data = src.read(window=win)
        win_transform = src.window_transform(win)
        data_crs = src_crs

    print(f"  Satellite image: window read {data.shape[1]}x{data.shape[2]} px")

    # Reproject if needed
    if data_crs != target_crs:
        print(f"  Satellite image: {data_crs} → {target_crs}")
        h, w = data.shape[1], data.shape[2]
        new_t, new_w, new_h = calculate_default_transform(
            data_crs, target_crs, w, h,
            left=win_transform.c,
            bottom=win_transform.f + win_transform.e * h,
            right=win_transform.c + win_transform.a * w,
            top=win_transform.f,
        )
        dst_bands = []
        for band in data:
            dst = np.zeros((new_h, new_w), dtype=band.dtype)
            reproject(
                source=band, destination=dst,
                src_transform=win_transform, src_crs=data_crs,
                dst_transform=new_t, dst_crs=target_crs,
                resampling=RSEnum.bilinear,
            )
            dst_bands.append(dst)
        data, win_transform = np.stack(dst_bands), new_t

    # Limit to 3 bands (RGB)
    rgb = data[:3]

    # Optional catchment clip
    if catchment_gdf is not None:
        try:
            from rasterio.features import geometry_mask
            cg = (catchment_gdf.to_crs(target_crs)
                  if catchment_gdf.crs != target_crs else catchment_gdf)
            mask = geometry_mask(
                [g.__geo_interface__ for g in cg.geometry],
                transform=win_transform,
                invert=False,
                out_shape=(rgb.shape[1], rgb.shape[2]),
            )
            rgb[:, mask] = 0
        except Exception as e:
            print(f"  [WARN] Catchment mask failed: {e}")

    # Normalise uint16/float → uint8 (2–98 percentile per band)
    if rgb.dtype != np.uint8:
        rgb = rgb.astype(np.float32)
        for i in range(3):
            b = rgb[i]
            valid = b[b > 0]
            p2, p98 = (np.percentile(valid, [2, 98])
                       if valid.size > 0 else (0.0, 1.0))
            rgb[i] = np.clip((b - p2) / (p98 - p2 + 1e-9) * 255, 0, 255)
        rgb = rgb.astype(np.uint8)

    rgb_hwc = np.moveaxis(rgb, 0, -1)  # (bands, H, W) → (H, W, bands)
    extent = (xmin_t, xmax_t, ymin_t, ymax_t)
    return rgb_hwc, extent


# ─────────────────────────────────────────────────────────────────────────────
# Raster reprojection helpers  (used by Plots_V3 zoom functions)
# ─────────────────────────────────────────────────────────────────────────────

def reproject_to_lv95(data: np.ndarray, profile: dict) -> tuple[np.ndarray, object]:
    """
    Reproject a raster array to LV95 (EPSG:2056) if it is not already in that CRS.

    Parameters
    ----------
    data    : 2-D numpy array (float)
    profile : Rasterio profile dict with keys 'crs' and 'transform'

    Returns
    -------
    (reprojected_array, lv95_transform)
    The original array and transform are returned unchanged if already LV95.
    """
    TARGET_CRS = rio.CRS.from_epsg(2056)
    src_crs = profile["crs"]
    if src_crs == TARGET_CRS:
        return data, profile["transform"]

    h, w = data.shape
    t = profile["transform"]
    new_transform, new_w, new_h = calculate_default_transform(
        src_crs, TARGET_CRS, w, h,
        left=t.c, bottom=t.f + t.e * h, right=t.c + t.a * w, top=t.f,
    )
    reprojected = np.full((new_h, new_w), np.nan, dtype="float32")
    reproject(
        source=data.astype("float32"),
        destination=reprojected,
        src_transform=t,
        src_crs=src_crs,
        dst_transform=new_transform,
        dst_crs=TARGET_CRS,
        resampling=Resampling.bilinear,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    print("   Raster reprojected to LV95 (EPSG:2056).")
    return reprojected, new_transform


def tile_from_lv95(
    data: np.ndarray,
    transform,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> tuple[np.ndarray | None, tuple | None]:
    """
    Extract a pixel tile from an LV95-projected array by coordinate bounds.

    Parameters
    ----------
    data      : 2-D numpy array already in LV95
    transform : Affine transform of the array
    xmin/xmax : LV95 easting bounds [m]
    ymin/ymax : LV95 northing bounds [m]

    Returns
    -------
    (tile, (tile_xmin, tile_xmax, tile_ymin, tile_ymax))
    or (None, None) if the region lies outside the array.
    """
    res_x = transform.a    # pixel width  [m]
    res_y = transform.e    # pixel height [m] (negative)
    origin_x = transform.c
    origin_y = transform.f
    h, w = data.shape

    col_min = max(0, int((xmin - origin_x) / res_x))
    col_max = min(w, int((xmax - origin_x) / res_x) + 1)
    row_min = max(0, int((ymax - origin_y) / res_y))   # res_y is negative
    row_max = min(h, int((ymin - origin_y) / res_y) + 1)

    if col_min >= col_max or row_min >= row_max:
        return None, None

    tile = data[row_min:row_max, col_min:col_max]
    extent = (
        origin_x + col_min * res_x,   # tile_xmin
        origin_x + col_max * res_x,   # tile_xmax
        origin_y + row_max * res_y,   # tile_ymin
        origin_y + row_min * res_y,   # tile_ymax
    )
    return tile, extent


# ─────────────────────────────────────────────────────────────────────────────
# Raster / vector functions
# ─────────────────────────────────────────────────────────────────────────────

def clip_raster_to_polygon(
    input_tif: str,
    clip_gdf: gpd.GeoDataFrame,
    output_tif: str,
) -> None:
    """Clip a raster to the geometry of a GeoDataFrame."""
    with rio.open(input_tif) as src:
        clip_reproj = clip_gdf.to_crs(src.crs)
        geoms = [geom.__geo_interface__ for geom in clip_reproj.geometry]
        out_image, out_transform = rio_mask(src, geoms, crop=True, nodata=-9999)
        out_meta = src.meta.copy()
        out_meta.update({
            "height":    out_image.shape[1],
            "width":     out_image.shape[2],
            "transform": out_transform,
            "nodata":    -9999,
        })
    with rio.open(output_tif, "w", **out_meta) as dst:
        dst.write(out_image)
    print(f"  Clipped → {output_tif}")


def vector_to_raster(
    gdf: gpd.GeoDataFrame,
    ref_tif: str,
    output_tif: str,
    burn_field: str = None,
    burn_value: float = 1.0,
    depth_field: str = None,
) -> None:
    """
    Burn a vector GeoDataFrame onto the raster grid of ref_tif.
    If depth_field is given → burn depth values.
    Otherwise → binary (1 = flooded).
    """
    from rasterio.features import rasterize as rio_rasterize

    with rio.open(ref_tif) as ref:
        meta = ref.meta.copy()
        meta.update(dtype="float32", nodata=-9999, count=1)
        transform = ref.transform
        shape = (ref.height, ref.width)
        ref_crs = ref.crs

    gdf_reproj = gdf.to_crs(ref_crs)

    if depth_field and depth_field in gdf_reproj.columns:
        shapes_iter = (
            (geom.__geo_interface__, float(val))
            for geom, val in zip(gdf_reproj.geometry, gdf_reproj[depth_field])
            if geom is not None and not geom.is_empty
        )
    else:
        shapes_iter = (
            (geom.__geo_interface__, burn_value)
            for geom in gdf_reproj.geometry
            if geom is not None and not geom.is_empty
        )

    burned = rio_rasterize(
        shapes_iter,
        out_shape=shape,
        transform=transform,
        fill=-9999,
        dtype="float32",
    )

    with rio.open(output_tif, "w", **meta) as dst:
        dst.write(burned, 1)
    print(f"  Vector → raster: {output_tif}")


def resample_to_reference(
    input_tif: str,
    ref_tif: str,
    output_tif: str,
    resampling_method=Resampling.nearest,
) -> None:
    """Reproject and resample input_tif to match the grid of ref_tif."""
    with rio.open(ref_tif) as ref:
        dst_crs = ref.crs
        dst_transform = ref.transform
        dst_width = ref.width
        dst_height = ref.height
        dst_nodata = ref.nodata if ref.nodata is not None else -9999

    with rio.open(input_tif) as src:
        dst_array = np.full((dst_height, dst_width), dst_nodata, dtype="float32")
        reproject(
            source=rio.band(src, 1),
            destination=dst_array,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=resampling_method,
        )
        meta = src.meta.copy()
        meta.update({
            "crs":       dst_crs,
            "transform": dst_transform,
            "width":     dst_width,
            "height":    dst_height,
            "nodata":    dst_nodata,
            "dtype":     "float32",
        })

    with rio.open(output_tif, "w", **meta) as dst:
        dst.write(dst_array, 1)
    print(f"  Resampled → {output_tif}")


# ─────────────────────────────────────────────────────────────────────────────
# Comparison and statistics
# ─────────────────────────────────────────────────────────────────────────────

def create_comparison_map(
    pgf_tif: str,
    ref_tif: str,
    output_tif: str,
    output_shp: str,
    output_png: str,
    satellite_tif: str = None,
    pgf_threshold: float = 0.0,
    ref_threshold: float = 0.0,
) -> tuple[dict, np.ndarray]:
    """
    Build the 3-zone comparison raster:
      1 = PyGeoFlood only   (blue)
      2 = Hazard map only   (red)
      3 = Both flooded      (purple)
      0 = Neither flooded

    Returns (stats dict, comparison array).
    """
    with rio.open(pgf_tif) as src:
        pgf = src.read(1).astype("float32")
        nodata_pgf = src.nodata if src.nodata is not None else -9999
        profile = src.profile.copy()
        pixel_area_m2 = abs(src.transform.a * src.transform.e)
        crs = src.crs

    with rio.open(ref_tif) as src:
        ref = src.read(1).astype("float32")
        nodata_ref = src.nodata if src.nodata is not None else -9999

    # Flood masks
    pgf_mask = (pgf > pgf_threshold) & (pgf != nodata_pgf) & np.isfinite(pgf)
    ref_mask  = (ref > ref_threshold) & (ref != nodata_ref) & np.isfinite(ref)

    # 3-zone raster
    comparison = np.zeros_like(pgf, dtype="int16")
    comparison[ pgf_mask & ~ref_mask] = 1  # PGF only
    comparison[~pgf_mask &  ref_mask] = 2  # hazard map only
    comparison[ pgf_mask &  ref_mask] = 3  # both

    # Write GeoTIFF
    out_profile = profile.copy()
    out_profile.update(dtype="int16", nodata=0, count=1, compress="lzw")
    with rio.open(output_tif, "w", **out_profile) as dst:
        dst.write(comparison, 1)
    print(f"\n  Comparison raster → {output_tif}")

    # Write shapefile (zone polygons)
    from shapely.geometry import shape as shapely_shape
    zone_labels = {1: "pgf_only", 2: "hazard_map_only", 3: "both"}
    geom_list, zone_list, label_list = [], [], []
    for val, label in zone_labels.items():
        mask_zone = (comparison == val).astype("uint8")
        for geom_dict, v in shapes(mask_zone, mask=mask_zone, transform=profile["transform"]):
            if v == 1:
                geom_list.append(shapely_shape(geom_dict))
                zone_list.append(val)
                label_list.append(label)
    if geom_list:
        gdf_zones = gpd.GeoDataFrame(
            {"zone": zone_list, "label": label_list},
            geometry=geom_list,
            crs=crs,
        )
        gdf_zones["area_m2"]  = gdf_zones.geometry.area
        gdf_zones["area_km2"] = gdf_zones["area_m2"] / 1e6
        gdf_zones.to_file(output_shp)
        print(f"  Comparison shapefile → {output_shp}")

    # Area statistics
    stats = {}
    for val, label in {**zone_labels, 0: "neither"}.items():
        count = np.sum(comparison == val)
        area_km2 = count * pixel_area_m2 / 1e6
        stats[label] = {"pixel": int(count), "area_km2": float(area_km2)}

    # Confusion matrix components
    TP = np.sum( pgf_mask &  ref_mask)
    FP = np.sum( pgf_mask & ~ref_mask)
    FN = np.sum(~pgf_mask &  ref_mask)
    TN = np.sum(~pgf_mask & ~ref_mask)
    total = TP + FP + FN + TN

    stats["metrics"] = {
        "Critical Success Index (CSI)": round(float(TP / (TP + FP + FN + 1e-9)), 4),
        "Proportion Correct (PC)":      round(float((TP + TN) / (total + 1e-9)), 4),
        "Bias Ratio":                   round(float((TP + FP) / (TP + FN + 1e-9)), 4),
        "Hit Rate (Recall)":            round(float(TP / (TP + FN + 1e-9)), 4),
        "TP": int(TP), "FP": int(FP),
        "FN": int(FN), "TN": int(TN),
        "pixels_pgf_total": int(np.sum(pgf_mask)),
        "pixels_ref_total": int(np.sum(ref_mask)),
    }

    _plot_comparison(comparison, profile, output_png, stats, satellite_tif)
    return stats, comparison


def _plot_comparison(
    comparison: np.ndarray,
    profile: dict,
    output_png: str,
    stats: dict,
    satellite_tif: str = None,
) -> None:
    """Render a Matplotlib map of the 3 comparison zones."""
    from matplotlib.colors import ListedColormap

    fig, ax = plt.subplots(figsize=(14, 10))

    left   = profile["transform"].c
    top    = profile["transform"].f
    right  = left + profile["width"]  * profile["transform"].a
    bottom = top  + profile["height"] * profile["transform"].e

    if satellite_tif:
        rgb, sat_extent = read_satellite_rgb(satellite_tif, profile)
        if rgb is not None:
            ax.imshow(rgb, extent=sat_extent, origin="upper",
                      interpolation="bilinear", zorder=0)

    cmap  = ListedColormap(["#ffffff00", "#2196F3", "#F44336", "#9C27B0"])
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
    norm  = matplotlib.colors.BoundaryNorm(bounds, cmap.N)

    ax.imshow(
        comparison, cmap=cmap, norm=norm,
        extent=[left, right, bottom, top],
        origin="upper", interpolation="nearest",
        alpha=0.75 if satellite_tif else 1.0,
    )

    s = stats
    patches = [
        mpatches.Patch(color="#2196F3",
                       label=f"PyGeoFlood only  "
                             f"({s.get('pgf_only', {}).get('area_km2', 0):.3f} km²)"),
        mpatches.Patch(color="#F44336",
                       label=f"Hazard map only  "
                             f"({s.get('hazard_map_only', {}).get('area_km2', 0):.3f} km²)"),
        mpatches.Patch(color="#9C27B0",
                       label=f"Both (matching)  "
                             f"({s.get('both', {}).get('area_km2', 0):.3f} km²)"),
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=10,
              framealpha=0.9, edgecolor="gray")

    m = s.get("metrics", {})
    title = (
        f"Comparison: PyGeoFlood vs. Hazard Map HQ100\n"
        f"CSI = {m.get('Critical Success Index (CSI)', 0):.3f}  |  "
        f"PC = {m.get('Proportion Correct (PC)', 0):.3f}  |  "
        f"Bias = {m.get('Bias Ratio', 0):.3f}  |  "
        f"Hit Rate = {m.get('Hit Rate (Recall)', 0):.3f}"
    )
    ax.set_title(title, fontsize=12, pad=12)
    ax.set_xlabel("Easting [m]")
    ax.set_ylabel("Northing [m]")
    ax.ticklabel_format(style="sci", axis="both", scilimits=(0, 0))

    plt.tight_layout()
    plt.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Map → {output_png}")


def print_stats(stats: dict) -> None:
    """Print area statistics and performance metrics."""
    print(f"\n{'='*60}")
    print("AREA STATISTICS")
    print(f"{'='*60}")
    zone_map = {
        "pgf_only":        "PyGeoFlood only",
        "hazard_map_only": "Hazard map only",
        "both":            "Both (matching)",
        "neither":         "Neither flooded",
    }
    for key, label in zone_map.items():
        d = stats.get(key, {})
        print(f"  {label:<30}  {d.get('area_km2', 0):>8.4f} km²  "
              f"({d.get('pixel', 0):>8} pixels)")

    print(f"\nMETRICS")
    print(f"{'-'*60}")
    for k, v in stats.get("metrics", {}).items():
        print(f"  {k:<45}  {v}")
    print(f"{'='*60}\n")


def export_raster_png(
    tif_path: str,
    png_path: str,
    title: str = "",
    cmap: str = "Blues",
    nodata_val: float = -9999,
) -> None:
    """Export a single raster band as a PNG for quick visual inspection."""
    with rio.open(tif_path) as src:
        data   = src.read(1).astype("float32")
        nodata = src.nodata if src.nodata is not None else nodata_val
        left, right = src.bounds.left, src.bounds.right
        bottom, top = src.bounds.bottom, src.bounds.top

    data_masked = np.where((data == nodata) | ~np.isfinite(data), np.nan, data)
    valid = data_masked[np.isfinite(data_masked)]
    if valid.size == 0:
        print(f"  WARNING: no valid values in {tif_path} – PNG skipped.")
        return

    fig, ax = plt.subplots(figsize=(10, 8))
    vmin, vmax = np.nanpercentile(valid, 2), np.nanpercentile(valid, 98)
    im = ax.imshow(data_masked, cmap=cmap, vmin=vmin, vmax=vmax,
                   extent=[left, right, bottom, top], origin="upper",
                   interpolation="nearest")
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    ax.set_title(title or Path(tif_path).stem, fontsize=11)
    ax.set_xlabel("Easting [m]")
    ax.set_ylabel("Northing [m]")
    ax.ticklabel_format(style="sci", axis="both", scilimits=(0, 0))
    plt.tight_layout()
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  PNG → {png_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Zoom plots  (comparison raster, 3-zone colour scheme)
# ─────────────────────────────────────────────────────────────────────────────

def plot_zoomed_lv95(
    comparison_tif: str,
    output_dir: str,
    zoom_regions: list[dict],
    satellite_tif: str = None,
    stats: dict = None,
) -> None:
    """
    Create zoomed PNG cutouts of the comparison raster using LV95 coordinates.
    Uses the fixed 3-zone colour scheme (blue / red / purple).
    For general-purpose zoom plots of arbitrary rasters, use plot_zoomed_lv95_raster
    in Plots_V3.py instead.

    Parameters
    ----------
    comparison_tif : Path to the comparison raster (zone values 0–3)
    output_dir     : Output directory for PNG files
    zoom_regions   : List of dicts, each with keys:
                       - "name"  : str   → filename suffix
                       - "xmin/xmax/ymin/ymax" : float → LV95 bounds [m]
                       - "title" : str, optional → plot title
    satellite_tif  : Optional path to satellite image for background
    stats          : Optional stats dict from create_comparison_map() for legend

    Example
    -------
    zoom_regions = [
        {"name": "village", "xmin": 2_700_000, "xmax": 2_702_500,
         "ymin": 1_185_000, "ymax": 1_187_500, "title": "Zoom: Village"},
    ]
    """
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from rasterio.transform import from_bounds as rio_from_bounds

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with rio.open(comparison_tif) as src:
        src_crs       = src.crs
        src_transform = src.transform
        data_full     = src.read(1).astype("float32")
        bounds_full   = src.bounds

    # Reproject to LV95 if needed
    data_full, new_transform = reproject_to_lv95(
        data_full,
        {"crs": src_crs, "transform": src_transform,
         "width": data_full.shape[1], "height": data_full.shape[0]},
    )

    cmap        = ListedColormap(["#ffffff00", "#2196F3", "#F44336", "#9C27B0"])
    bounds_norm = [-0.5, 0.5, 1.5, 2.5, 3.5]
    norm        = BoundaryNorm(bounds_norm, cmap.N)

    res_x    = new_transform.a
    res_y    = new_transform.e

    for region in zoom_regions:
        name  = region["name"]
        xmin, xmax = region["xmin"], region["xmax"]
        ymin, ymax = region["ymin"], region["ymax"]
        title = region.get("title", f"Zoom: {name}")

        # Skip regions with all-zero coordinates (not configured)
        if xmin == 0 and xmax == 0 and ymin == 0 and ymax == 0:
            print(f"  NOTE '{name}': all coordinates are 0 – skipping.")
            continue

        tile, extent = tile_from_lv95(data_full, new_transform, xmin, xmax, ymin, ymax)
        if tile is None:
            ox, oy = new_transform.c, new_transform.f
            h_px, w_px = data_full.shape
            print(f"  WARNING '{name}': zoom region outside raster extent – skipping.")
            print(f"    Raster extent (LV95): "
                  f"E {ox:.0f}–{ox + w_px*res_x:.0f} "
                  f"/ N {oy + h_px*res_y:.0f}–{oy:.0f}")
            continue

        tile_xmin, tile_xmax, tile_ymin, tile_ymax = extent

        fig, ax = plt.subplots(figsize=(10, 8))

        # Satellite background (optional)
        if satellite_tif:
            zoom_profile = {
                "crs":       rio.CRS.from_epsg(2056),
                "transform": rio_from_bounds(
                    xmin, ymin, xmax, ymax,
                    width=max(1, int((xmax - xmin) / abs(res_x))),
                    height=max(1, int((ymax - ymin) / abs(res_y))),
                ),
                "width":  max(1, int((xmax - xmin) / abs(res_x))),
                "height": max(1, int((ymax - ymin) / abs(res_y))),
            }
            rgb, sat_ext = read_satellite_rgb(satellite_tif, zoom_profile)
            if rgb is not None:
                ax.imshow(rgb, extent=sat_ext, origin="upper",
                          interpolation="bilinear", zorder=0)

        ax.imshow(
            tile, cmap=cmap, norm=norm,
            extent=[tile_xmin, tile_xmax, tile_ymin, tile_ymax],
            origin="upper", interpolation="nearest",
            alpha=0.75 if satellite_tif else 1.0,
        )

        # Legend
        s = stats or {}
        patches = [
            mpatches.Patch(color="#2196F3",
                           label=f"PyGeoFlood only "
                                 f"({s.get('pgf_only', {}).get('area_km2', 0):.3f} km² total)"),
            mpatches.Patch(color="#F44336",
                           label=f"Hazard map only "
                                 f"({s.get('hazard_map_only', {}).get('area_km2', 0):.3f} km² total)"),
            mpatches.Patch(color="#9C27B0",
                           label=f"Both            "
                                 f"({s.get('both', {}).get('area_km2', 0):.3f} km² total)"),
        ]
        ax.legend(handles=patches, loc="lower right", fontsize=9,
                  framealpha=0.9, edgecolor="gray")

        ax.set_title(
            f"{title}\nLV95: E {xmin:.0f}–{xmax:.0f} / N {ymin:.0f}–{ymax:.0f}",
            fontsize=11,
        )
        ax.set_xlabel("LV95 Easting [m]")
        ax.set_ylabel("LV95 Northing [m]")

        span_x, span_y = xmax - xmin, ymax - ymin
        grid_interval = 500 if min(span_x, span_y) > 1000 else 100
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(grid_interval))
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(grid_interval))
        ax.tick_params(axis="both", labelsize=8)
        ax.grid(True, linestyle="--", alpha=0.4, color="gray")

        ax.annotate(
            f"{grid_interval} m",
            xy=(0.02, 0.03), xycoords="axes fraction",
            fontsize=8, color="black",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7),
        )

        png_path = str(out / f"comparison_zoom_{name}.png")
        plt.tight_layout()
        plt.savefig(png_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  Zoom PNG '{name}' → {png_path}")

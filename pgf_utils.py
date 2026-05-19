"""
pgf_utils.py
============
Shared utility functions for all pyGeoFlood workflows.

Contains:
  - clip_dem_with_buffer      – Clip DEM to catchment extent with buffer
  - clip_dem_to_bbox          – Clip DEM to bounding box
  - clip_vector_to_bbox       – Clip shapefile to bounding box
  - remove_streamorders       – Remove stream orders from flowline shapefile
  - get_uniform_depth_from_nc – Read mean precipitation from MeteoSwiss NetCDF
  - compute_hq100_gumbel      – Compute HQ100 from gauge data via Gumbel distribution
  - prepare_catchment         – Load/save subcatchment and gauge, optional bbox clip
  - prepare_dem               – Clip DEM to subcatchment or bounding box
  - prepare_flowline          – Filter flowline and clip to DEM extent
  - init_pgf                  – Initialise pyGeoFlood (roughness, flowline, catchment)
  - run_base_pgf_steps        – Shared PGF pre-processing steps up to calculate_src()
  - merge_fim_fsm             – Merge FIM and FSM (maximum inundation depth per pixel)
  - print_output_files        – List output files and check existence
"""

import numpy as np
import geopandas as gpd
import rasterio as rio
import rasterio.mask
import netCDF4 as nc
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from scipy.stats import gumbel_r
import pandas as pd

from pathlib import Path
from pygeoflood import pyGeoFlood


# ─────────────────────────────────────────────────────────────────────────────
# DEM functions
# ─────────────────────────────────────────────────────────────────────────────

def clip_dem_with_buffer(dem_path: str, subcatch_path, out_path: str, buffer_m: float = 500) -> str:
    """
    Clip DEM to catchment extent with a buffer.

    Parameters
    ----------
    dem_path      : Path to the raw DEM
    subcatch_path : Path to the subcatchment shapefile or GeoDataFrame
    out_path      : Output path for the clipped DEM
    buffer_m      : Buffer size in metres (default: 500)

    Returns
    -------
    out_path : str
    """
    if isinstance(subcatch_path, gpd.GeoDataFrame):
        catchment = subcatch_path
    else:
        catchment = gpd.read_file(subcatch_path)

    with rio.open(dem_path) as src:
        if catchment.crs.to_epsg() != src.crs.to_epsg():
            catchment = catchment.to_crs(src.crs)

        catchment_buffered = catchment.copy()
        catchment_buffered["geometry"] = catchment.geometry.buffer(buffer_m)
        shapes = [geom.__geo_interface__ for geom in catchment_buffered.geometry]

        out_image, out_transform = rasterio.mask.mask(
            src, shapes, crop=True, nodata=-9999
        )
        out_meta = src.meta.copy()
        out_meta.update({
            "driver":    "GTiff",
            "height":    out_image.shape[1],
            "width":     out_image.shape[2],
            "transform": out_transform,
            "nodata":    -9999,
            "compress":  "lzw",
        })

    with rio.open(out_path, "w", **out_meta) as dst:
        dst.write(out_image)

    data = out_image[0].astype(float)
    valid = data[data > -9000]
    nodata_pct = 100 * np.sum(data <= -9000) / data.size
    print(f"DEM clipped with {buffer_m:.0f} m buffer: {out_path}")
    print(f"  Size:       {out_meta['width']} x {out_meta['height']} px")
    print(f"  NoData:     {nodata_pct:.1f}%")
    if len(valid) > 0:
        print(f"  Elevation:  {valid.min():.1f} – {valid.max():.1f} m a.s.l.")
    return out_path


def clip_dem_to_bbox(dem_path: str, bbox: dict, out_path: str) -> str:
    """
    Clip DEM to a rectangular bounding box (LV95).

    Parameters
    ----------
    dem_path : Path to the raw DEM
    bbox     : {"xmin": ..., "xmax": ..., "ymin": ..., "ymax": ...} in LV95
    out_path : Output path for the clipped DEM

    Returns
    -------
    out_path : str
    """
    from rasterio.windows import from_bounds as window_from_bounds

    with rio.open(dem_path) as src:
        window = window_from_bounds(
            bbox["xmin"], bbox["ymin"],
            bbox["xmax"], bbox["ymax"],
            transform=src.transform,
        ).round_offsets().round_lengths()

        full_window = rio.windows.Window(0, 0, src.width, src.height)
        window = window.intersection(full_window)
        if window.width <= 0 or window.height <= 0:
            raise ValueError(
                f"Bbox {bbox} lies completely outside the DEM extent {src.bounds}"
            )

        data = src.read(window=window)
        out_transform = src.window_transform(window)
        out_meta = src.meta.copy()
        out_meta.update({
            "driver":    "GTiff",
            "height":    int(window.height),
            "width":     int(window.width),
            "transform": out_transform,
            "nodata":    src.nodata if src.nodata is not None else -9999,
            "compress":  "lzw",
        })

    with rio.open(out_path, "w", **out_meta) as dst:
        dst.write(data)

    arr = data[0].astype(float)
    nd = out_meta["nodata"]
    valid = arr[arr != nd]
    nodata_pct = 100 * np.sum(arr == nd) / arr.size
    print(f"DEM clipped to bbox: {out_path}")
    print(f"  Bbox:       E {bbox['xmin']}–{bbox['xmax']}, N {bbox['ymin']}–{bbox['ymax']}")
    print(f"  Size:       {out_meta['width']} x {out_meta['height']} px")
    print(f"  NoData:     {nodata_pct:.1f}%")
    if len(valid) > 0:
        print(f"  Elevation:  {valid.min():.1f} – {valid.max():.1f} m a.s.l.")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Vector functions
# ─────────────────────────────────────────────────────────────────────────────

def clip_vector_to_bbox(shp_path: str, bbox: dict, out_path: str, crs_epsg: int = 2056):
    """
    Clip a shapefile to a rectangular bounding box.

    Returns
    -------
    out_path (str) or None if no features remain after clipping.
    """
    from shapely.geometry import box as shp_box

    gdf = gpd.read_file(shp_path)
    bbox_geom = shp_box(bbox["xmin"], bbox["ymin"], bbox["xmax"], bbox["ymax"])
    bbox_gdf = gpd.GeoDataFrame({"geometry": [bbox_geom]}, crs=f"EPSG:{crs_epsg}")

    if gdf.crs != bbox_gdf.crs:
        gdf = gdf.to_crs(bbox_gdf.crs)

    clipped = gpd.clip(gdf, bbox_gdf)
    if clipped.empty:
        print(f"  ⚠ {shp_path}: no features within bbox.")
        return None

    clipped.to_file(out_path)
    print(f"  Vector clipped to bbox: {len(gdf)} → {len(clipped)} features → {out_path}")
    return out_path


def remove_streamorders(
    flowline_path: str,
    order_col: str,
    remove_orders: list,
    out_path: str,
) -> gpd.GeoDataFrame:
    """
    Remove specified stream orders from a flowline shapefile.

    Parameters
    ----------
    flowline_path : Path to the original flowline shapefile
    order_col     : Column name of the stream order field (e.g. 'FLOZ')
    remove_orders : List of stream orders to remove (e.g. [1, 2])
    out_path      : Output path for the filtered shapefile

    Returns
    -------
    GeoDataFrame without the removed stream orders
    """
    gdf = gpd.read_file(flowline_path)

    print(f"Loaded:   {len(gdf)} features")
    print(f"Columns:  {list(gdf.columns)}")
    print(f"\nStream order distribution ('{order_col}'):")
    print(gdf[order_col].value_counts().sort_index().to_string())

    mask = ~gdf[order_col].isin(remove_orders)
    gdf_filtered = gdf[mask].copy()

    print(f"\nRemoved (order {remove_orders}): {len(gdf) - len(gdf_filtered)} features")
    print(f"Retained:                        {len(gdf_filtered)} features")

    gdf_filtered.to_file(out_path)
    print(f"\nSaved: {out_path}")
    return gdf_filtered


# ─────────────────────────────────────────────────────────────────────────────
# Hydrological calculations
# ─────────────────────────────────────────────────────────────────────────────

def get_uniform_depth_from_nc(
    nc_path: str,
    shp_path: str,
    return_period: int = 100,
    probability_index: int = 1,
    uniform_depth_override: float = 0,
) -> float:
    """
    Read mean areal precipitation for a catchment from a MeteoSwiss NetCDF file.

    Parameters
    ----------
    nc_path                 : Path to the NetCDF file (LV95 coordinates)
    shp_path                : Path to the catchment shapefile
    return_period           : Return period in years (2|5|10|20|30|50|100|200|300), default 100
    probability_index       : 0 = 2.5% | 1 = 50% (median) | 2 = 97.5%, default 1
    uniform_depth_override  : If > 0, this value is returned directly (overrides NetCDF lookup)

    Returns
    -------
    float : Mean precipitation depth over the catchment in metres
    """
    if uniform_depth_override > 0:
        print(f"  → uniform_depth (manual override): {uniform_depth_override:.4f} m")
        return uniform_depth_override

    ds = nc.Dataset(nc_path)
    var_name = f"X{return_period}"
    if var_name not in ds.variables:
        available = [v for v in ds.variables if v.startswith("X") and v[1:].isdigit()]
        raise ValueError(
            f"Return period {return_period} not available. "
            f"Available: {sorted(available, key=lambda x: int(x[1:]))}"
        )

    E = ds.variables["E"][:]
    N = ds.variables["N"][:]
    precip = ds.variables[var_name][0, probability_index, :, :]
    precip = np.where(precip <= -99.9, np.nan, precip)
    ds.close()

    shp = gpd.read_file(shp_path)
    bounds = shp.total_bounds  # (minE, minN, maxE, maxN)
    minE, minN, maxE, maxN = bounds

    e_idx = np.where((E >= minE) & (E <= maxE))[0]
    n_idx = np.where((N >= minN) & (N <= maxN))[0]

    if len(e_idx) == 0 or len(n_idx) == 0:
        raise ValueError(
            f"Shapefile lies outside the NetCDF extent!\n"
            f"  Shapefile: E={minE:.0f}–{maxE:.0f}, N={minN:.0f}–{maxN:.0f}\n"
            f"  NetCDF:    E={E.min():.0f}–{E.max():.0f}, N={N.min():.0f}–{N.max():.0f}"
        )

    precip_clip = precip[np.ix_(n_idx, e_idx)]
    mean_precip_mm = float(np.nanmean(precip_clip))
    mean_precip_m = mean_precip_mm / 1000

    print(f"  Return period:       {return_period} years")
    print(f"  Probability index:   {probability_index} "
          f"({['2.5%', '50% (median)', '97.5%'][probability_index]})")
    print(f"  Grid cells:          {precip_clip.size} ({len(n_idx)} N x {len(e_idx)} E)")
    print(f"  Mean precipitation:  {mean_precip_mm:.2f} mm")
    print(f"  → uniform_depth = {mean_precip_m:.4f} m")
    return mean_precip_m


def compute_hq100_gumbel(
    gauge_file: str,
    col_date: str,
    col_q: str,
    use_annual_max_directly: bool = False,
    q_foen_override: float = 0,
) -> float:
    """
    Compute HQ100 from gauge data using a Gumbel distribution (EV1).

    Parameters
    ----------
    gauge_file              : Path to the CSV or Excel gauge file
    col_date                : Column name for the date field
    col_q                   : Column name for the discharge field [m³/s]
    use_annual_max_directly : True → file already contains annual maxima
    q_foen_override         : If > 0, this value is returned directly (overrides Gumbel fit)

    Returns
    -------
    hq100 : float [m³/s]
    """
    suffix = Path(gauge_file).suffix.lower()
    df = None
    if suffix in [".xlsx", ".xls"]:
        df = pd.read_excel(gauge_file)
    else:
        for sep in [",", ";", "\t", "|"]:
            try:
                _df = pd.read_csv(gauge_file, sep=sep, encoding="utf-8")
                if len(_df.columns) > 1:
                    df = _df
                    if col_q in df.columns:
                        break
            except UnicodeDecodeError:
                try:
                    _df = pd.read_csv(gauge_file, sep=sep, encoding="latin-1")
                    if len(_df.columns) > 1:
                        df = _df
                        if col_q in df.columns:
                            break
                except Exception:
                    continue
            except Exception:
                continue
        if df is None:
            df = pd.read_csv(gauge_file, sep=None, engine="python")

    print(f"  Columns read: {list(df.columns)}")
    print(f"  First rows:\n{df.head(3).to_string()}\n")

    if col_q not in df.columns:
        raise ValueError(
            f"Column '{col_q}' not found.\n"
            f"  Available columns: {list(df.columns)}\n"
            f"  → Please update COL_Q in the configuration block."
        )

    if use_annual_max_directly:
        annual_max = df[col_q].dropna().values
    else:
        df[col_date] = pd.to_datetime(df[col_date], format="%Y-%m-%d", errors="coerce")
        df = df.dropna(subset=[col_date, col_q])
        df["year"] = df[col_date].dt.year
        annual_max = df.groupby("year")[col_q].max().values

    n = len(annual_max)
    print(f"\n  Gauge data: {n} annual maxima")
    print(f"  Min: {annual_max.min():.1f}  Max: {annual_max.max():.1f}  "
          f"Mean: {annual_max.mean():.1f} m³/s")

    mu, beta = gumbel_r.fit(annual_max, method="MM")

    return_periods = [2, 5, 10, 20, 50, 100, 200]
    print(f"\n  Gumbel fit: μ = {mu:.2f}, β = {beta:.2f}")
    print(f"\n  Quantiles:")
    print(f"  {'T [years]':>10}  {'HQ [m³/s]':>12}")
    print(f"  {'-'*25}")
    hq100 = None
    for T in return_periods:
        hq = gumbel_r.ppf(1 - 1/T, loc=mu, scale=beta)
        print(f"  {T:>10}  {hq:>12.2f}")
        if T == 100:
            hq100 = hq

    print(f"\n  → HQ100 = {hq100:.2f} m³/s  (computed from CAMELS_CH data)")
    print(f"  → HQ100 = {q_foen_override} m³/s  (FOEN value, used if > 0)")

    if q_foen_override > 0:
        return q_foen_override
    return hq100


# ─────────────────────────────────────────────────────────────────────────────
# Workflow building blocks
# ─────────────────────────────────────────────────────────────────────────────

def prepare_catchment(
    catchment_shp: str,
    gauge_shp: str,
    gauge_id: int,
    gauge_id_col: str,
    catchment_id: str,
    out_dir: Path,
    base_dir: Path,
    use_bbox: bool,
    bbox: dict,
) -> tuple[str, str, str]:
    """
    Load subcatchment and gauge shapefiles and save them to disk.
    If USE_BBOX is active, the subcatchment is additionally clipped to the bbox.

    Returns
    -------
    (subcatch_path, subcatch_path_effective, gauge_path)
    """
    print("[ 1 ] Loading catchment shapefile and filtering by gauge_id")
    catchments = gpd.read_file(catchment_shp)
    subcatch = catchments[catchments[gauge_id_col] == gauge_id].copy()
    if subcatch.empty:
        raise ValueError(f"No subcatchment found with {gauge_id_col}={gauge_id}!")

    subcatch_path = str(base_dir / f"subcatchment_{catchment_id}.shp")
    if not Path(subcatch_path).exists():
        subcatch.to_file(subcatch_path)
    print(f"   Saved: {subcatch_path}")
    print(f"   Area:  {subcatch.geometry.area.sum()/1e6:.2f} km²")

    if use_bbox:
        print("   → USE_BBOX active: clipping subcatchment to bbox")
        subcatch_bbox_path = str(out_dir / f"subcatchment_{catchment_id}_bbox.shp")
        clipped = clip_vector_to_bbox(subcatch_path, bbox, subcatch_bbox_path)
        if clipped is None:
            raise ValueError(
                "The bbox does not intersect with the subcatchment – "
                "please check the coordinates."
            )
        subcatch_path_effective = subcatch_bbox_path
    else:
        subcatch_path_effective = subcatch_path

    print("\n[ 2 ] Loading gauge shapefile and filtering by gauge_id")
    gauges = gpd.read_file(gauge_shp)
    gauge = gauges[gauges[gauge_id_col] == gauge_id].copy()
    if gauge.empty:
        raise ValueError(f"No gauge found with {gauge_id_col}={gauge_id}!")

    gauge_path = str(base_dir / f"gauge_{catchment_id}.shp")
    if not Path(gauge_path).exists():
        gauge.to_file(gauge_path)
    print(f"   Gauge coordinates: {gauge.geometry.iloc[0]}")

    return subcatch_path, subcatch_path_effective, gauge_path


def prepare_dem(
    dem_raw_path: str,
    resolution_label: str,
    out_dir: Path,
    subcatch_path: str,
    use_bbox: bool,
    bbox: dict,
) -> str:
    """
    Clip DEM to either the bounding box or the subcatchment extent with buffer.

    Returns
    -------
    dem_clipped_path : str
    """
    if use_bbox:
        print(f"\n[ 3 ] Clipping DEM ({resolution_label}) to bbox")
        dem_clipped_path = str(out_dir / f"dem_{resolution_label}_bbox.tif")
        clip_dem_to_bbox(dem_raw_path, bbox, dem_clipped_path)
    else:
        print(f"\n[ 3 ] Clipping DEM ({resolution_label}) to subcatchment")
        dem_clipped_path = str(out_dir / f"dem_{resolution_label}.tif")
        clip_dem_with_buffer(dem_raw_path, subcatch_path, dem_clipped_path, buffer_m=500)
    return dem_clipped_path


def prepare_flowline(
    flowline_shp: str,
    dem_clipped_path: str,
    out_dir: Path,
    base_dir: Path,
    streamorder_col: str,
    remove_orders: list,
    require_flowline: bool = False,
) -> str | None:
    """
    Filter stream orders and clip the flowline to the DEM extent.

    Parameters
    ----------
    require_flowline : True → raises FileNotFoundError if no shapefile is found (V3)

    Returns
    -------
    flowline_clipped : str or None
    """
    print(f"\n[ 4 ] Filtering flowline and clipping to DEM extent")

    if not Path(flowline_shp).is_file():
        if require_flowline:
            raise FileNotFoundError(
                f"FLOWLINE_SHP not found: {flowline_shp}\n"
                "This workflow requires a flowline shapefile!"
            )
        print("   No flowline shapefile found – skipping")
        return None

    flowline_filtered_path = str(base_dir / "flowline_filtered.shp")
    remove_streamorders(
        flowline_path=flowline_shp,
        order_col=streamorder_col,
        remove_orders=remove_orders,
        out_path=flowline_filtered_path,
    )

    pgf_tmp = pyGeoFlood(dem_path=dem_clipped_path, project_dir=str(out_dir))
    flowline_clipped = pgf_tmp.clip_to_dem(
        flowline_path=flowline_filtered_path,
        output_path=str(out_dir / "flowline_clipped.shp"),
        buffer_pixels=2,
    )
    print(f"   Flowline saved: {flowline_clipped}")
    return flowline_clipped


def init_pgf(
    dem_clipped_path: str,
    out_dir: Path,
    resolution_label: str,
    subcatch_path_effective: str,
    flowline_clipped: str | None,
    land_cover_shp: str,
) -> pyGeoFlood:
    """
    Initialise pyGeoFlood with roughness raster, flowline, and catchment.

    Returns
    -------
    pgf : pyGeoFlood
    """
    print(f"\n[ 5 ] Initialising pyGeoFlood")
    pgf = pyGeoFlood(dem_path=dem_clipped_path, project_dir=str(out_dir))

    if flowline_clipped:
        pgf.flowline_path = flowline_clipped
    pgf.catchment_path = subcatch_path_effective

    if Path(land_cover_shp).is_file():
        roughness_path = pgf.create_roughness_raster(
            bodenbedeckung_path=land_cover_shp,
            output_path=str(out_dir / f"roughness_{resolution_label}.tif"),
        )
        pgf.custom_roughness_path = roughness_path
        print(f"   Roughness raster set: {roughness_path}")
    else:
        print("   No land cover shapefile found – using default roughness (n=0.04)")

    return pgf


def run_base_pgf_steps(pgf: pyGeoFlood) -> None:
    """
    Run the shared PGF pre-processing steps up to and including calculate_src().
    Used by V2 and QwArea (V3 skips extract_channel_network).
    """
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
    pgf.extract_channel_network()
    pgf.calculate_hand()
    pgf.segment_channel_network()
    pgf.delineate_segment_catchments()
    pgf.vectorize_segment_catchments()
    pgf.calculate_src()


def merge_fim_fsm(pgf: pyGeoFlood, reproject_fsm: bool = False) -> str:
    """
    Merge FIM and FSM to produce maximum inundation depth per pixel.

    Parameters
    ----------
    reproject_fsm : True → reproject FSM onto the FIM grid before merging
                    (required for V2 / OriginalFlowlines due to possible grid differences)

    Returns
    -------
    combined_path : str
    """
    print(f"\n[ 7 ] Merging FIM and FSM:")

    with rio.open(str(pgf.fim_path)) as fim_src:
        fim = fim_src.read(1).astype(float)
        profile = fim_src.profile
        fim_nodata = fim_src.nodata
        fim[fim == fim_nodata] = np.nan
        fim_transform = fim_src.transform
        fim_crs = fim_src.crs
        fim_shape = fim.shape

    if reproject_fsm:
        with rio.open(str(pgf.fsm_inundation_path)) as fsm_src:
            fsm_aligned = np.empty(fim_shape, dtype=float)
            reproject(
                source=rio.band(fsm_src, 1),
                destination=fsm_aligned,
                src_transform=fsm_src.transform,
                src_crs=fsm_src.crs,
                dst_transform=fim_transform,
                dst_crs=fim_crs,
                resampling=Resampling.nearest,
                src_nodata=fsm_src.nodata,
                dst_nodata=np.nan,
            )
            fsm_aligned = fsm_aligned.astype(float)
        combined = np.nansum([fim, fsm_aligned], axis=0)
        combined_out = np.where(
            np.isnan(fim) & np.isnan(fsm_aligned),
            profile["nodata"],
            combined,
        )
    else:
        with rio.open(str(pgf.fsm_inundation_path)) as fsm_src:
            fsm = fsm_src.read(1).astype(float)
            fsm[fsm == fsm_src.nodata] = np.nan
        combined = np.nansum([fim, fsm], axis=0)
        combined_out = np.where(np.isnan(combined), profile["nodata"], combined)

    combined_path = str(
        pgf.project_dir / f"{Path(pgf.dem_path).stem}_combined_inundation.tif"
    )
    with rio.open(combined_path, "w", **profile) as dst:
        dst.write(combined_out.astype(profile["dtype"]), 1)

    print(f"   Saved: {combined_path}")
    return combined_path


def print_output_files(output_files: dict, resolution_label: str, out_dir: Path) -> None:
    """
    List output files and check whether each one exists on disk.
    """
    print(f"\n[ 8 ] Output files in project directory:")
    max_len = max(len(k) for k in output_files)
    for name, path in output_files.items():
        exists = "✓" if path and Path(path).exists() else "✗"
        print(f"  {exists}  {name:<{max_len}}  {path or '–'}")
    print(f"\n{'='*60}")
    print(f"  Workflow complete – resolution: {resolution_label}")
    print(f"  All files in: {out_dir.resolve()}")
    print(f"{'='*60}\n")

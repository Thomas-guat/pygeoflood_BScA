"""
Plots_V3.py
===========
Visualisation of pyGeoFlood results after the full workflow.

Generated plots:
    1. Inundation Map    – FIM raster + channel network + segment catchments
    2. HAND raster       – Height Above Nearest Drainage
    3. Synthetic Rating Curves (SRC) – selected segments
    4. Flood Stage Overview – stage per HYDROID
    5. DEM + Channel Network overview
    6. SRC all segments overlaid
    7. River Attributes + roughness distribution

Usage:
    python Plots_V3.py --dem /path/to/dem.tif [--pgf_dir /path/to/project]
    or: edit the paths in the CONFIGURATION block below directly.
"""

import argparse
import sys
import matplotlib.ticker as mticker
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import rasterio as rio
from matplotlib.cm import ScalarMappable
from mpl_toolkits.axes_grid1 import make_axes_locatable
from shapely.geometry import box as shapely_box

from gkoa_utils import read_satellite_rgb, reproject_to_lv95, tile_from_lv95

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION – EDIT HERE
# ─────────────────────────────────────────────────────────────────────────────

CATCHMENT_ID     = "2327"
RESOLUTION_LABEL = "2m"    # "2m" | "0.5m"
FIM_VARIANT      = "fim"   # "fim" | "fsm" | "combined"

FIM_FILENAMES = {
    "fim":      "fim.tif",
    "fsm":      "fsm_inundation.tif",
    "combined": "combined_inundation.tif",
}

# ─── Internal path construction ──────────────────────────────────────────────
_DIR             = f"Catchment_{CATCHMENT_ID}_V5_qArea"
DEFAULT_DEM      = f"{_DIR}/{RESOLUTION_LABEL}/dem_{RESOLUTION_LABEL}.tif"  # add _bbox if needed
DEFAULT_DEM_STEM = f"dem_{RESOLUTION_LABEL}"                                 # add _bbox if needed
SUBCATCHMENT_SHP = f"{_DIR}/subcatchment_{CATCHMENT_ID}.shp"
DEFAULT_PGF_DIR  = f"{_DIR}/{RESOLUTION_LABEL}"
OUTPUT_DIR       = f"{_DIR}/{RESOLUTION_LABEL}/Catchment_{CATCHMENT_ID}_Plots_{RESOLUTION_LABEL}/{FIM_VARIANT}"
SATELLITE_TIF    = f"{_DIR}/swissimage_merged.tif"   # set to None to disable

# ─── Zoom regions (LV95 / EPSG:2056) ─────────────────────────────────────────
ZOOM_REGIONS = [
    {
        "name":  "area_1",
        "xmin":  2_786_200,
        "xmax":  2_786_700,
        "ymin":  1_183_000,
        "ymax":  1_183_500,
        "title": "Zoom: Area 1",
    },
]

# ─── FIM colour classes ───────────────────────────────────────────────────────
# Number of colours must equal number of breaks. Any number of classes is fine.
FIM_BREAKS = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5]   # class boundaries [m]
FIM_COLORS = [
    "#ffffcc",   # very light yellow
    "#c7e9b4",   # light green
    "#7fcdbb",   # teal
    "#41b6c4",   # blue-green
    "#1d91c0",   # medium blue
    "#225ea8",   # dark blue
    "#0c2c84",   # very dark blue
    "#4a0010",   # dark red
]
# Alternatives:
# warm:     ["#ffffb2","#fecc5c","#fd8d3c","#f03b20","#bd0026","#7a0023","#3d0010","#1a0007"]
# green-red:["#d9f0a3","#addd8e","#78c679","#41ab5d","#238443","#fd8d3c","#f03b20","#bd0026"]

# ─────────────────────────────────────────────────────────────────────────────
# Helper functions (plot-specific)
# ─────────────────────────────────────────────────────────────────────────────

def resolve_paths(dem_path: str, pgf_dir: str = None, stem: str = None) -> dict:
    """Derive all standard output paths from the DEM path and project directory."""
    dem  = Path(dem_path)
    base = Path(pgf_dir) if pgf_dir else dem.parent
    stem = stem if stem is not None else dem.stem
    p = lambda suffix: base / f"{stem}_{suffix}"
    return {
        "dem":                       dem,
        "subcatchment":              Path(SUBCATCHMENT_SHP),
        "fim":                       p(FIM_FILENAMES[FIM_VARIANT]),
        "hand":                      p("HAND.tif"),
        "channel_network":           p("channel_network.shp"),
        "segmented_channel_network": p("segmented_channel_network.shp"),
        "segment_catchments_vector": p("segment_catchments.shp"),
        "segment_catchments_raster": p("segment_catchments.tif"),
        "src":                       p("src.csv"),
        "flood_stage":               p("flood_stage.csv"),
        "river_attributes":          p("river_attributes.csv"),
        "basins":                    p("basins.tif"),
        "filtered_dem":              p("filtered.tif"),
        "slope":                     p("slope.tif"),
    }


def read_raster_safe(path):
    """Read a raster; returns (array, profile, transform) or (None, None, None)."""
    if path is None or not Path(path).is_file():
        return None, None, None
    with rio.open(path) as ds:
        arr = ds.read(1).astype(float)
        nodata = ds.nodata
        if nodata is not None:
            arr[arr == nodata] = np.nan
        return arr, ds.profile, ds.transform


def read_vector_safe(path):
    """Read a shapefile; returns a GeoDataFrame or None."""
    if path is None or not Path(path).is_file():
        return None
    return gpd.read_file(path)


def add_colorbar(ax, im, label="", size="4%", pad=0.05):
    """Attach a right-side colour bar to an axes."""
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size=size, pad=pad)
    plt.colorbar(im, cax=cax, label=label)


def build_fim_cmap():
    """
    Build a ListedColormap + BoundaryNorm from FIM_BREAKS / FIM_COLORS.
    Called by both plot_inundation and plot_zoomed_lv95_raster so that the
    main plot and zoom plots share exactly the same colour scheme.
    """
    from matplotlib.colors import ListedColormap, BoundaryNorm
    assert len(FIM_COLORS) == len(FIM_BREAKS), (
        f"FIM_COLORS ({len(FIM_COLORS)}) must have the same number of entries as "
        f"FIM_BREAKS ({len(FIM_BREAKS)})"
    )
    cmap = ListedColormap(FIM_COLORS)
    norm = BoundaryNorm(FIM_BREAKS + [999.0], cmap.N)
    return cmap, norm


def raster_extent(profile):
    """Return (left, right, bottom, top) for imshow extent."""
    t = profile["transform"]
    w, h = profile["width"], profile["height"]
    return (t.c, t.c + t.a * w, t.f + t.e * h, t.f)


def dem_bounds(profile):
    """Return (xmin, ymin, xmax, ymax) of the raster."""
    t = profile["transform"]
    w, h = profile["width"], profile["height"]
    return t.c, t.f + t.e * h, t.c + t.a * w, t.f


def clip_gdf_to_dem(gdf, profile):
    """Clip a GeoDataFrame to the DEM extent; reproject if needed."""
    xmin, ymin, xmax, ymax = dem_bounds(profile)
    dem_crs = profile["crs"]
    if gdf.crs != dem_crs:
        gdf = gdf.to_crs(dem_crs)
    bbox = shapely_box(xmin, ymin, xmax, ymax)
    try:
        gdf = gdf[gdf.intersects(bbox)].copy()
        gdf["geometry"] = gdf.geometry.intersection(bbox)
        gdf = gdf[~gdf.is_empty]
        return gdf
    except Exception as e:
        print(f"   [WARN] Clip failed: {e}")
        return gdf


def set_ax_to_dem(ax, profile):
    """Set axis limits and data limits exactly to the DEM extent."""
    from matplotlib.transforms import Bbox
    xmin, ymin, xmax, ymax = dem_bounds(profile)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.dataLim = Bbox.from_extents(xmin, ymin, xmax, ymax)
    for artist in ax.collections + ax.lines + ax.images:
        artist.set_clip_on(True)
        artist.set_clip_box(ax.bbox)


def apply_inverse_mask(ax, mask_gdf, profile):
    """Paint everything outside the catchment with the background colour."""
    xmin, ymin, xmax, ymax = dem_bounds(profile)
    world_box = shapely_box(xmin - 50000, ymin - 50000, xmax + 50000, ymax + 50000)
    if mask_gdf.crs != profile["crs"]:
        mask_gdf = mask_gdf.to_crs(profile["crs"])
    catchment_geom = mask_gdf.unary_union
    inverse_geom = world_box.difference(catchment_geom)
    mask_to_plot = gpd.GeoDataFrame(geometry=[inverse_geom], crs=profile["crs"])
    mask_to_plot.plot(ax=ax, color="#EAEAEA", zorder=5, edgecolor="none")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 1: Inundation Map
# ─────────────────────────────────────────────────────────────────────────────

def plot_inundation(paths, out_dir, show_plot=False):
    print("→ Plot 1: Inundation Map ...")
    fim, fim_profile, _ = read_raster_safe(paths["fim"])
    dem, dem_profile, _ = read_raster_safe(paths["dem"])
    subcatch = read_vector_safe(paths.get("subcatchment"))

    if fim is None:
        print("   [SKIP] FIM raster not found:", paths["fim"])
        return

    ref_profile = dem_profile if dem_profile is not None else fim_profile
    xmin, ymin, xmax, ymax = dem_bounds(ref_profile)

    fig, ax = plt.subplots(figsize=(12, 10))

    # Background: satellite image (if available), fallback to hillshade
    sat_loaded = False
    if SATELLITE_TIF:
        rgb, sat_extent = read_satellite_rgb(SATELLITE_TIF, ref_profile, subcatch)
        if rgb is not None:
            ax.imshow(rgb, extent=sat_extent, origin="upper",
                      interpolation="bilinear", zorder=0)
            sat_loaded = True

    if not sat_loaded and dem is not None:
        ext = raster_extent(dem_profile)
        ls = mcolors.LightSource(azdeg=315, altdeg=45)
        dem_nonan = np.where(np.isnan(dem), np.nanmin(dem), dem)
        hs = ls.hillshade(dem_nonan, vert_exag=2)
        ax.imshow(hs, cmap="gray", extent=ext, origin="upper", alpha=0.5)

    # FIM – discrete classes (edit FIM_BREAKS / FIM_COLORS above)
    fim_cmap, fim_norm = build_fim_cmap()
    fim_masked = np.ma.masked_invalid(fim)
    fim_masked = np.ma.masked_where(fim_masked <= 0, fim_masked)
    ext_fim = raster_extent(fim_profile)
    im = ax.imshow(fim_masked, cmap=fim_cmap, norm=fim_norm,
                   extent=ext_fim, origin="upper", alpha=0.85)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.05)
    cb = plt.colorbar(im, cax=cax, ticks=FIM_BREAKS)
    cb.ax.set_yticklabels([f"{v} m" for v in FIM_BREAKS])
    cb.set_label("Water depth [m]")

    # Vector overlays
    cn = read_vector_safe(paths["channel_network"])
    if cn is not None:
        if cn.crs != ref_profile["crs"]:
            cn = cn.to_crs(ref_profile["crs"])
        cn.plot(ax=ax, color="#c60cd3", linewidth=1, zorder=2)

    scv = read_vector_safe(paths["segment_catchments_vector"])
    if scv is not None:
        if scv.crs != ref_profile["crs"]:
            scv = scv.to_crs(ref_profile["crs"])
        scv.boundary.plot(ax=ax, color="#444", linewidth=0.4, linestyle="--", zorder=3)

    if subcatch is not None:
        apply_inverse_mask(ax, subcatch, ref_profile)
        subcatch.boundary.plot(ax=ax, color="black", linewidth=1.0, zorder=6)

    ax.set_title("Flood Inundation Map (FIM)", fontsize=15, fontweight="bold")
    ax.set_xlabel("Easting")
    ax.set_ylabel("Northing")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    plt.tight_layout()
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    out = out_dir / "01_inundation_map.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.1)
    print(f"   Saved: {out}")
    if show_plot:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2: HAND raster
# ─────────────────────────────────────────────────────────────────────────────

def plot_hand(paths, out_dir, show_plot=False):
    print("→ Plot 2: HAND raster ...")
    hand, hand_profile, _ = read_raster_safe(paths["hand"])
    subcatch = read_vector_safe(paths.get("subcatchment"))

    if hand is None:
        print("   [SKIP] HAND raster not found:", paths["hand"])
        return

    fig, ax = plt.subplots(figsize=(12, 9))
    ext = raster_extent(hand_profile)
    hand_masked = np.ma.masked_invalid(hand)
    vmax = np.nanpercentile(hand, 98)
    im = ax.imshow(hand_masked, cmap="terrain", extent=ext,
                   origin="upper", vmin=0, vmax=vmax)
    add_colorbar(ax, im, label="HAND [m]")

    cn = read_vector_safe(paths["channel_network"])
    if cn is not None:
        cn = clip_gdf_to_dem(cn, hand_profile)
        cn.plot(ax=ax, color="royalblue", linewidth=1.0, label="Channel network")
        ax.legend(loc="lower right", fontsize=8)

    if subcatch is not None:
        apply_inverse_mask(ax, subcatch, hand_profile)
        subcatch.boundary.plot(ax=ax, color="black", linewidth=0.8, zorder=6)

    set_ax_to_dem(ax, hand_profile)
    ax.set_title("Height Above Nearest Drainage (HAND)", fontsize=15, fontweight="bold")
    ax.set_xlabel("Easting")
    ax.set_ylabel("Northing")
    plt.tight_layout()
    set_ax_to_dem(ax, hand_profile)

    out = out_dir / "02_hand.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"   Saved: {out}")
    if show_plot:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Plot 3: Synthetic Rating Curves (selected segments)
# ─────────────────────────────────────────────────────────────────────────────

def plot_src(paths, out_dir, n_segments=12, show_plot=False):
    print("→ Plot 3: Synthetic Rating Curves ...")
    src_path = paths["src"]
    if not Path(src_path).is_file():
        print("   [SKIP] SRC CSV not found:", src_path)
        return

    src = pd.read_csv(src_path)
    hydroids = src["HYDROID"].unique()
    step = max(1, len(hydroids) // n_segments)
    selected = hydroids[::step][:n_segments]

    ncols = 4
    nrows = int(np.ceil(len(selected) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 4, nrows * 3.5),
                             sharex=False, sharey=False)
    axes = np.array(axes).flatten()

    for idx, hydroid in enumerate(selected):
        ax = axes[idx]
        seg = src[src["HYDROID"] == hydroid].sort_values("Stage_m")
        ax.plot(seg["Discharge_cms"], seg["Stage_m"], color="#1a6faf", linewidth=1.8)
        ax.fill_betweenx(seg["Stage_m"], seg["Discharge_cms"],
                         alpha=0.15, color="#1a6faf")
        ax.set_title(f"HYDROID {hydroid}", fontsize=9)
        ax.set_xlabel("Q [m³/s]", fontsize=8)
        ax.set_ylabel("Stage [m]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, linestyle="--", alpha=0.4)

    for ax in axes[len(selected):]:
        ax.set_visible(False)

    fig.suptitle("Synthetic Rating Curves (SRC) – Selected Segments",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = out_dir / "03_src.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"   Saved: {out}")
    if show_plot:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Plot 4: Flood Stage Overview
# ─────────────────────────────────────────────────────────────────────────────

def plot_flood_stage(paths, out_dir, show_plot=False):
    print("→ Plot 4: Flood Stage Overview ...")
    fs_path = paths["flood_stage"]
    if not Path(fs_path).is_file():
        print("   [SKIP] Flood stage CSV not found:", fs_path)
        return

    df = pd.read_csv(fs_path).sort_values("HYDROID")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    colors = plt.cm.RdYlBu_r(
        (df["Stage_m"] - df["Stage_m"].min()) /
        (df["Stage_m"].max() - df["Stage_m"].min() + 1e-9)
    )
    ax.bar(df["HYDROID"], df["Stage_m"], color=colors, edgecolor="none", width=0.8)
    ax.set_xlabel("HYDROID")
    ax.set_ylabel("Flood Stage [m]")
    ax.set_title("Flood Stage per Segment", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    ax2 = axes[1]
    ax2.hist(df["Stage_m"].dropna(), bins=30, color="#1a6faf",
             edgecolor="white", linewidth=0.5)
    ax2.set_xlabel("Flood Stage [m]")
    ax2.set_ylabel("Number of Segments")
    ax2.set_title("Flood Stage Distribution", fontweight="bold")
    ax2.axvline(df["Stage_m"].median(), color="red", linestyle="--",
                linewidth=1.5, label=f"Median: {df['Stage_m'].median():.2f} m")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Flood Stage – Overview", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = out_dir / "04_flood_stage.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"   Saved: {out}")
    if show_plot:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Plot 5: DEM + Channel Network
# ─────────────────────────────────────────────────────────────────────────────

def plot_dem_channel(paths, out_dir, show_plot=False):
    print("→ Plot 5: DEM + Channel Network ...")
    dem, dem_profile, _ = read_raster_safe(paths["dem"])
    subcatch = read_vector_safe(paths.get("subcatchment"))

    if dem is None:
        print("   [SKIP] DEM not found:", paths["dem"])
        return

    fig, ax = plt.subplots(figsize=(12, 10))
    ext = raster_extent(dem_profile)
    dem_masked = np.ma.masked_invalid(dem)
    im = ax.imshow(dem_masked, cmap="terrain", extent=ext, origin="upper",
                   vmin=np.nanpercentile(dem, 2),
                   vmax=np.nanpercentile(dem, 98))
    add_colorbar(ax, im, label="Elevation [m a.s.l.]")

    cn = read_vector_safe(paths["channel_network"])
    if cn is not None:
        cn = clip_gdf_to_dem(cn, dem_profile)
        cn.plot(ax=ax, color="royalblue", linewidth=1.2, label="Channel network")

    scn = read_vector_safe(paths["segmented_channel_network"])
    if scn is not None:
        scn = clip_gdf_to_dem(scn, dem_profile)
        scn.plot(ax=ax, column="HYDROID", cmap="tab20",
                 linewidth=0.8, alpha=0.7, label="Segments")

    if subcatch is not None:
        apply_inverse_mask(ax, subcatch, dem_profile)
        subcatch.boundary.plot(ax=ax, color="black", linewidth=1.0, zorder=6)

    set_ax_to_dem(ax, dem_profile)
    ax.set_title("DEM with Extracted Channel Network", fontsize=15, fontweight="bold")
    ax.set_xlabel("Easting")
    ax.set_ylabel("Northing")
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    set_ax_to_dem(ax, dem_profile)

    out = out_dir / "05_dem_channel.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"   Saved: {out}")
    if show_plot:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Plot 6: SRC – all segments overlaid
# ─────────────────────────────────────────────────────────────────────────────

def plot_src_all(paths, out_dir, show_plot=False):
    print("→ Plot 6: SRC – All Segments Overlaid ...")
    src_path = paths["src"]
    if not Path(src_path).is_file():
        print("   [SKIP] SRC CSV not found:", src_path)
        return

    src = pd.read_csv(src_path)
    fig, ax = plt.subplots(figsize=(10, 6))
    hydroids = src["HYDROID"].unique()
    cmap = plt.cm.viridis
    norm = mcolors.Normalize(vmin=hydroids.min(), vmax=hydroids.max())

    for hydroid in hydroids:
        seg = src[src["HYDROID"] == hydroid].sort_values("Stage_m")
        ax.plot(seg["Discharge_cms"], seg["Stage_m"],
                color=cmap(norm(hydroid)), linewidth=0.7, alpha=0.6)

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="HYDROID")

    ax.set_xlabel("Discharge Q [m³/s]", fontsize=11)
    ax.set_ylabel("Stage [m]", fontsize=11)
    ax.set_title("Synthetic Rating Curves – All Segments", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    out = out_dir / "06_src_all.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"   Saved: {out}")
    if show_plot:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Plot 7: River Attributes + Roughness distribution
# ─────────────────────────────────────────────────────────────────────────────

def plot_river_attributes(paths, out_dir, show_plot=False):
    """
    Row 1 – histograms: Area, Slope, Length
    Row 2 – Manning's n roughness: histogram + bar chart per segment
    """
    print("→ Plot 7: River Attributes ...")
    ra_path = paths["river_attributes"]
    if not Path(ra_path).is_file():
        print("   [SKIP] River attributes CSV not found:", ra_path)
        return

    ra = pd.read_csv(ra_path)
    attr_cols = [c for c in ["Area_km2", "Slope", "Length_km"] if c in ra.columns]
    has_roughness = "Roughness" in ra.columns

    if not attr_cols and not has_roughness:
        print("   [SKIP] No usable columns found in river_attributes.csv")
        return

    nrows = 2 if has_roughness else 1
    ncols = max(len(attr_cols), 2)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 4.5, nrows * 4),
                             gridspec_kw={"hspace": 0.45, "wspace": 0.35})
    if nrows == 1:
        axes = axes[np.newaxis, :]
    if ncols == 1:
        axes = axes[:, np.newaxis]

    # Row 1: hydraulic attributes
    for col_idx, col in enumerate(attr_cols):
        ax = axes[0, col_idx]
        data = ra[col].dropna()
        ax.hist(data, bins=25, color="#2ca02c", edgecolor="white", linewidth=0.5)
        ax.axvline(data.median(), color="red", linestyle="--", linewidth=1.5,
                   label=f"Median: {data.median():.4g}")
        ax.set_xlabel(col, fontsize=10)
        ax.set_ylabel("Number of segments", fontsize=10)
        ax.set_title(col, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    for col_idx in range(len(attr_cols), ncols):
        axes[0, col_idx].set_visible(False)

    # Row 2: roughness
    if has_roughness:
        rough = ra["Roughness"].dropna()
        norm_r = mcolors.Normalize(vmin=rough.min(), vmax=rough.max())
        cmap_r = plt.cm.YlOrRd

        # 2a: histogram
        ax_hist = axes[1, 0]
        counts, bin_edges, patches = ax_hist.hist(
            rough, bins=20, color="#8856a7", edgecolor="white", linewidth=0.5)
        for patch, left in zip(patches, bin_edges[:-1]):
            patch.set_facecolor(cmap_r(norm_r(left)))
        ax_hist.axvline(rough.median(), color="#333", linestyle="--", linewidth=1.5,
                        label=f"Median: {rough.median():.4f}")
        ax_hist.axvline(rough.mean(), color="royalblue", linestyle=":",
                        linewidth=1.5, label=f"Mean: {rough.mean():.4f}")
        ax_hist.set_xlabel("Manning's n (Roughness)", fontsize=10)
        ax_hist.set_ylabel("Number of segments", fontsize=10)
        ax_hist.set_title("Roughness – Distribution", fontweight="bold")
        ax_hist.grid(axis="y", linestyle="--", alpha=0.4)

        ref_values = {
            "River channel (0.030)": 0.030,
            "Meadow (0.035)":        0.035,
            "Shrubs (0.060)":        0.060,
            "Forest (0.100)":        0.100,
        }
        for label, val in ref_values.items():
            if rough.min() <= val <= rough.max() * 1.1:
                ax_hist.axvline(val, color="gray", linestyle="-.", linewidth=0.8,
                                alpha=0.6, label=label)
        ax_hist.legend(fontsize=7, loc="upper right")

        # 2b: bar chart sorted by roughness
        ax_bar = axes[1, 1]
        ra_sorted = ra[["HYDROID", "Roughness"]].dropna().sort_values("Roughness")
        bar_colors = cmap_r(norm_r(ra_sorted["Roughness"].values))
        ax_bar.bar(range(len(ra_sorted)), ra_sorted["Roughness"].values,
                   color=bar_colors, edgecolor="none", width=1.0)
        ax_bar.set_xlabel("Segments (sorted by roughness)", fontsize=10)
        ax_bar.set_ylabel("Manning's n", fontsize=10)
        ax_bar.set_title("Roughness per Segment", fontweight="bold")
        ax_bar.grid(axis="y", linestyle="--", alpha=0.4)

        sm = ScalarMappable(cmap=cmap_r, norm=norm_r)
        sm.set_array([])
        plt.colorbar(sm, ax=ax_bar, label="Manning's n", pad=0.02)

        for col_idx in range(2, ncols):
            axes[1, col_idx].set_visible(False)

    fig.suptitle("River Attributes – Distribution", fontsize=14,
                 fontweight="bold", y=1.01)
    plt.tight_layout()
    out = out_dir / "07_river_attributes.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"   Saved: {out}")
    if show_plot:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Zoom plot  (general-purpose: any raster, any cmap/norm)
# ─────────────────────────────────────────────────────────────────────────────

def plot_zoomed_lv95_raster(
    raster_path,
    label: str,
    cmap_name,           # str OR ListedColormap object
    cb_label: str,
    out_dir: Path,
    zoom_regions: list,
    vmin=None,
    vmax=None,
    norm=None,           # BoundaryNorm for discrete classes (e.g. FIM)
    cb_ticks=None,
    cb_ticklabels=None,
    channel_network_path=None,
    satellite_path=None,
    show_plot: bool = False,
):
    """
    Zoomed PNG cutouts of an arbitrary raster using LV95 coordinates.

    cmap_name and norm are passed in from outside so that the main plot and
    zoom plots share exactly the same colour scheme (build_fim_cmap()).

    Note: for the 3-zone comparison raster use gkoa_utils.plot_zoomed_lv95 instead.
    """
    if not Path(raster_path).is_file():
        print(f"   [SKIP] Raster not found: {raster_path}")
        return
    if not zoom_regions:
        return

    print(f"→ Zoom plots ({label.upper()}) ...")
    data, profile, _ = read_raster_safe(raster_path)
    if data is None:
        return

    # Reproject to LV95 using gkoa_utils helper
    data_lv95, transform_lv95 = reproject_to_lv95(data, profile)

    cn = read_vector_safe(channel_network_path) if channel_network_path else None
    if cn is not None and cn.crs != rio.CRS.from_epsg(2056):
        cn = cn.to_crs(epsg=2056)

    for region in zoom_regions:
        name  = region["name"]
        xmin, xmax = region["xmin"], region["xmax"]
        ymin, ymax = region["ymin"], region["ymax"]
        title = region.get("title", f"Zoom – {label.upper()}: {name}")

        # Extract tile using gkoa_utils helper
        tile, extent = tile_from_lv95(data_lv95, transform_lv95, xmin, xmax, ymin, ymax)
        if tile is None:
            ox, oy = transform_lv95.c, transform_lv95.f
            h_px, w_px = data_lv95.shape
            print(f"   WARNING '{name}': zoom region outside raster extent – skipping.")
            print(f"   Raster extent (LV95): "
                  f"E {ox:.0f}–{ox + w_px * transform_lv95.a:.0f} / "
                  f"N {oy + h_px * transform_lv95.e:.0f}–{oy:.0f}")
            continue

        tile_xmin, tile_xmax, tile_ymin, tile_ymax = extent
        tile_masked = np.ma.masked_invalid(tile)
        tile_masked = np.ma.masked_where(tile_masked <= 0, tile_masked)

        v_lo = vmin if vmin is not None else (
            float(np.nanpercentile(tile[tile > 0], 2)) if np.any(tile > 0) else 0)
        v_hi = vmax if vmax is not None else (
            float(np.nanpercentile(tile[tile > 0], 98)) if np.any(tile > 0) else 1)

        fig, ax = plt.subplots(figsize=(10, 8))

        # Satellite background (optional)
        if satellite_path:
            zoom_profile = {
                "crs":       rio.CRS.from_epsg(2056),
                "transform": rio.transform.from_bounds(
                    xmin, ymin, xmax, ymax,
                    width=int((xmax - xmin) / transform_lv95.a),
                    height=int((ymax - ymin) / abs(transform_lv95.e)),
                ),
                "width":  int((xmax - xmin) / transform_lv95.a),
                "height": int((ymax - ymin) / abs(transform_lv95.e)),
            }
            rgb, sat_ext = read_satellite_rgb(satellite_path, zoom_profile, catchment_gdf=None)
            if rgb is not None:
                ax.imshow(rgb, extent=sat_ext, origin="upper",
                          interpolation="bilinear", zorder=0)

        im = ax.imshow(
            tile_masked,
            cmap=cmap_name,
            norm=norm,
            extent=[tile_xmin, tile_xmax, tile_ymin, tile_ymax],
            origin="upper",
            interpolation="bilinear",
            **({"vmin": v_lo, "vmax": v_hi} if norm is None else {}),
        )

        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4%", pad=0.05)
        cb = plt.colorbar(im, cax=cax)
        if cb_ticks is not None:
            cb.set_ticks(cb_ticks)
        if cb_ticklabels is not None:
            cb.ax.set_yticklabels(cb_ticklabels)
        cb.set_label(cb_label)

        if cn is not None:
            cn.plot(ax=ax, color="#c60cd3", linewidth=1.0)

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")

        span = min(xmax - xmin, ymax - ymin)
        grid_interval = (
            1000 if span > 5000 else
             500 if span > 2000 else
             200 if span > 800  else
             100
        )
        ax.xaxis.set_major_locator(mticker.MultipleLocator(grid_interval))
        ax.yaxis.set_major_locator(mticker.MultipleLocator(grid_interval))
        ax.tick_params(axis="both", labelsize=8)
        ax.grid(True, linestyle="--", alpha=0.35, color="gray")
        ax.annotate(
            f"⊢{'─' * 6}⊣  {grid_interval} m",
            xy=(0.02, 0.03), xycoords="axes fraction", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8),
        )
        ax.set_title(
            f"{title}\nLV95: E {xmin:.0f}–{xmax:.0f} / N {ymin:.0f}–{ymax:.0f}",
            fontsize=11,
        )
        ax.set_xlabel("LV95 Easting [m]")
        ax.set_ylabel("LV95 Northing [m]")

        plt.tight_layout()
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

        out_path = out_dir / f"zoom_{label}_{name}.png"
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"   Saved: {out_path}")
        if show_plot:
            plt.show()
        plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Visualise pyGeoFlood results"
    )
    parser.add_argument("--dem",     type=str, default=DEFAULT_DEM)
    parser.add_argument("--stem",    type=str, default=DEFAULT_DEM_STEM)
    parser.add_argument("--pgf_dir", type=str, default=DEFAULT_PGF_DIR)
    parser.add_argument("--out_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--no_show", action="store_true")
    parser.add_argument("--n_src",   type=int, default=12)
    args = parser.parse_args()

    if args.dem is None:
        parser.print_help()
        print("\nError: --dem is required.")
        sys.exit(1)

    dem_path = Path(args.dem)
    if not dem_path.is_file():
        print(f"Error: DEM not found: {dem_path}")
        sys.exit(1)

    paths   = resolve_paths(args.dem, args.pgf_dir, args.stem)
    out_dir = Path(args.out_dir) if args.out_dir else dem_path.parent / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {out_dir}\n")

    show_plot = False  # True = display plots interactively

    # Generate all plots
    plot_inundation(paths, out_dir, show_plot)
    plot_hand(paths, out_dir, show_plot)
    plot_src(paths, out_dir, n_segments=args.n_src, show_plot=show_plot)
    plot_flood_stage(paths, out_dir, show_plot)
    plot_dem_channel(paths, out_dir, show_plot)
    plot_src_all(paths, out_dir, show_plot)
    plot_river_attributes(paths, out_dir, show_plot)

    # Zoom plots – FIM and HAND use the same cmap as the main plots
    if ZOOM_REGIONS:
        fim_cmap, fim_norm = build_fim_cmap()   # build once, use twice
        plot_zoomed_lv95_raster(
            raster_path=paths["fim"],
            label="fim",
            cmap_name=fim_cmap,
            norm=fim_norm,
            cb_label="Water depth [m]",
            cb_ticks=FIM_BREAKS,
            cb_ticklabels=[f"{v} m" for v in FIM_BREAKS],
            out_dir=out_dir,
            zoom_regions=ZOOM_REGIONS,
            vmin=0,
            channel_network_path=paths["channel_network"],
            satellite_path=SATELLITE_TIF,
            show_plot=show_plot,
        )
        plot_zoomed_lv95_raster(
            raster_path=paths["hand"],
            label="hand",
            cmap_name="terrain",
            cb_label="HAND [m]",
            out_dir=out_dir,
            zoom_regions=ZOOM_REGIONS,
            vmin=0,
            channel_network_path=paths["channel_network"],
            satellite_path=SATELLITE_TIF,
            show_plot=show_plot,
        )

    print(f"\n✓ All plots saved to: {out_dir}")


if __name__ == "__main__":
    main()

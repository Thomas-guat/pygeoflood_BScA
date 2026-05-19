"""
compare_fim.py
--------------
Compares two Flood Inundation Maps (FIMs) of the same area.

The two FIMs may differ in any of the following ways:
  - Spatial resolution (e.g. 0.5 m vs. 2 m)
  - Rainfall scenario (e.g. different storm durations or return periods)
  - Modelling approach (e.g. channel network from GeoNet vs. VECTOR25)
  - Boundary conditions or any other model input

If the two rasters have different resolutions or extents, the finer / source
raster is reprojected onto the grid of the reference raster before metrics are
computed, so that both binary masks are pixel-aligned.

Performance metrics are computed treating RASTER_A as the reference
(analogous to "observed") and RASTER_B as the simulation being evaluated.

Dependencies:
    pip install rasterio numpy matplotlib
"""

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from pathlib import Path


# ──────────────────────────────────────────────────────────────────────────────
# Configuration – adjust paths and labels here
# ──────────────────────────────────────────────────────────────────────────────

# Path to the reference FIM (treated as "ground truth" for metric calculation)
PATH_A = "Catchment_2185_V2/2m/dem_2m_bbox_fim.tif"

# Path to the FIM being evaluated / compared against the reference
PATH_B = "Catchment_2185_V5_flowlinesfromVECTOR25/2m/dem_2m_bbox_fim.tif"

# Short descriptive labels used in plots and console output
LABEL_A = "Channel from GeoNet (PGF)"        # reference
LABEL_B = "Channel from VECTOR25 (swisstopo)" # evaluated FIM

# Water depth threshold [m] above which a pixel is classified as flooded
THRESHOLD = 0.01

# Output path for the comparison figure (set to None to display interactively)
OUTPUT_PLOT = "Catchment_2185_V5_flowlinesfromVECTOR25/GeoNet_vs_VECTOR25.png"


# ──────────────────────────────────────────────────────────────────────────────
# 1. Raster I/O
# ──────────────────────────────────────────────────────────────────────────────

def load_raster(path: str):
    """
    Read a single-band raster into a float32 NumPy array.

    NoData values are replaced with NaN so they are excluded from all
    subsequent masking and metric calculations.

    Parameters
    ----------
    path : str
        File path to a GeoTIFF (or any rasterio-supported format).

    Returns
    -------
    data : np.ndarray, shape (rows, cols), dtype float32
    profile : dict
        Rasterio profile containing CRS, transform, and other metadata.
    """
    with rasterio.open(path) as src:
        data    = src.read(1).astype("float32")
        profile = src.profile.copy()
        nodata  = src.nodata
    if nodata is not None:
        data[data == nodata] = np.nan
    return data, profile


# ──────────────────────────────────────────────────────────────────────────────
# 2. Grid alignment
#    The source raster is reprojected onto the reference grid so that both
#    arrays share identical dimensions, CRS, and pixel alignment.
#    Average resampling preserves water depth values when aggregating pixels.
# ──────────────────────────────────────────────────────────────────────────────

def align_to_reference(source_data, source_profile, ref_data, ref_profile):
    """
    Reproject *source_data* onto the grid defined by *ref_profile*.

    Uses average resampling, which is appropriate for continuous variables
    such as water depth: sub-pixel values are averaged rather than simply
    sampled, preserving the overall water volume signal.

    Parameters
    ----------
    source_data : np.ndarray
        Raster array to be reprojected (e.g. the finer-resolution FIM or
        the FIM from a different scenario).
    source_profile : dict
        Rasterio profile of *source_data* (CRS, transform, …).
    ref_data : np.ndarray
        Reference raster array whose grid is used as the reprojection target.
    ref_profile : dict
        Rasterio profile of *ref_data*.

    Returns
    -------
    dest : np.ndarray
        *source_data* reprojected to the reference grid, same shape as
        *ref_data*, dtype float32.
    """
    dest = np.full(ref_data.shape, np.nan, dtype="float32")
    reproject(
        source=source_data,
        destination=dest,
        src_transform=source_profile["transform"],
        src_crs=source_profile["crs"],
        dst_transform=ref_profile["transform"],
        dst_crs=ref_profile["crs"],
        resampling=Resampling.average,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    return dest


# ──────────────────────────────────────────────────────────────────────────────
# 3. Binary flood mask and performance metrics
# ──────────────────────────────────────────────────────────────────────────────

def make_mask(data: np.ndarray, threshold: float) -> np.ndarray:
    """
    Convert a water-depth raster to a binary flood mask.

    A pixel is classified as *flooded* if its value is finite (not NaN)
    and exceeds *threshold*.

    Parameters
    ----------
    data : np.ndarray
        Water depth array.
    threshold : float
        Minimum water depth [m] to classify a pixel as flooded.

    Returns
    -------
    np.ndarray of bool, same shape as *data*.
    """
    return np.isfinite(data) & (data > threshold)


def compute_metrics(mask_a, mask_b, cell_area_m2):
    """
    Compute binary classification metrics comparing mask_b to mask_a.

    mask_a is treated as the reference ("observed"), mask_b as the
    simulation being evaluated.

    Confusion matrix terminology (from the perspective of mask_b):
      TP – both FIMs show flooding
      FP – only mask_b shows flooding  (over-prediction)
      FN – only mask_a shows flooding  (under-prediction / missed flood)
      TN – neither FIM shows flooding

    Metrics
    -------
    CSI  (Critical Success Index / Threat Score) = TP / (TP + FP + FN)
         Ranges 0–1; higher is better. Ignores TN.
    PC   (Proportion Correct)  = (TP + TN) / total
    Bias = (TP + FP) / (TP + FN)
         > 1 means B over-predicts; < 1 means B under-predicts.
    Hit Rate (Recall)          = TP / (TP + FN)
    IoU  (Intersection over Union) = TP / (TP + FP + FN)

    Parameters
    ----------
    mask_a : np.ndarray of bool   – reference FIM
    mask_b : np.ndarray of bool   – evaluated FIM
    cell_area_m2 : float          – area of one pixel [m²]

    Returns
    -------
    areas   : dict   – flooded areas in km² for key sub-sets
    metrics : dict   – scalar performance metrics + raw TP/FP/FN/TN counts
    TP, FP, FN : int – raw pixel counts (needed for the classification plot)
    """
    TP = np.sum( mask_a &  mask_b)
    FP = np.sum(~mask_a &  mask_b)   # B flooded, A not → over-prediction
    FN = np.sum( mask_a & ~mask_b)   # A flooded, B not → under-prediction
    TN = np.sum(~mask_a & ~mask_b)
    total = TP + FP + FN + TN

    csi  = TP / (TP + FP + FN + 1e-9)
    pc   = (TP + TN) / (total + 1e-9)
    bias = (TP + FP) / (TP + FN + 1e-9)
    hr   = TP / (TP + FN + 1e-9)
    iou  = TP / (TP + FP + FN + 1e-9)

    def px2km2(n):
        """Convert pixel count to area in km²."""
        return n * cell_area_m2 / 1e6

    areas = {
        f"Only {LABEL_A} (FN)": px2km2(FN),
        f"Only {LABEL_B} (FP)": px2km2(FP),
        "Both (TP)":            px2km2(TP),
        f"{LABEL_A} total":     px2km2(int(np.sum(mask_a))),
        f"{LABEL_B} total":     px2km2(int(np.sum(mask_b))),
        "Union":                px2km2(TP + FP + FN),
    }

    metrics = {
        "Critical Success Index (CSI)": round(float(csi),  4),
        "Proportion Correct (PC)":      round(float(pc),   4),
        "Bias Ratio":                   round(float(bias), 4),
        "Hit Rate (Recall)":            round(float(hr),   4),
        "TP": int(TP), "FP": int(FP), "FN": int(FN), "TN": int(TN),
    }
    return areas, metrics, TP, FP, FN


# ──────────────────────────────────────────────────────────────────────────────
# 4. Visualisation
# ──────────────────────────────────────────────────────────────────────────────

def plot_results(mask_a, mask_b, areas, metrics, profile):
    """
    Create a three-panel comparison figure:

      Left   – spatial classification map (TP / FP / FN / no-flood)
      Centre – bar chart of flooded areas [km²]
      Right  – table of performance metrics

    The figure is saved to OUTPUT_PLOT if defined, otherwise displayed
    interactively.

    Parameters
    ----------
    mask_a  : np.ndarray of bool  – reference flood mask (aligned to ref grid)
    mask_b  : np.ndarray of bool  – evaluated flood mask
    areas   : dict                – flooded area statistics from compute_metrics
    metrics : dict                – performance metrics from compute_metrics
    profile : dict                – rasterio profile of the reference raster
                                    (used to derive the map extent)
    """
    # Build a 4-class classification array for the map
    # 0 = no flooding, 1 = only A (FN), 2 = only B (FP), 3 = both (TP)
    class_arr = np.zeros(mask_b.shape, dtype=np.uint8)
    class_arr[mask_a & ~mask_b] = 1   # only reference → blue
    class_arr[~mask_a & mask_b] = 2   # only evaluated → red
    class_arr[mask_a & mask_b]  = 3   # both agree     → purple

    colors = ["#e8e8e8", "#2166ac", "#d6604d", "#762a83"]
    cmap   = ListedColormap(colors)

    tr = profile["transform"]
    rows, cols = class_arr.shape
    extent = [tr.c, tr.c + tr.a * cols, tr.f + tr.e * rows, tr.f]

    fig = plt.figure(figsize=(18, 8))
    fig.patch.set_facecolor("#1a1a2e")

    # ── Left panel: spatial classification map ─────────────────────────────
    ax_map = fig.add_axes([0.03, 0.08, 0.44, 0.84])
    ax_map.imshow(class_arr, cmap=cmap, vmin=0, vmax=3,
                  extent=extent, interpolation="none", aspect="auto")
    ax_map.set_facecolor("#1a1a2e")
    ax_map.tick_params(colors="white", labelsize=7)
    for sp in ax_map.spines.values():
        sp.set_edgecolor("#444")
    ax_map.set_title(
        f"FIM Comparison:  {LABEL_A}  vs.  {LABEL_B}",
        color="white", fontsize=12, fontweight="bold", pad=10)
    ax_map.set_xlabel("Easting [m]",  color="#aaa", fontsize=8)
    ax_map.set_ylabel("Northing [m]", color="#aaa", fontsize=8)

    patches = [
        mpatches.Patch(color=colors[0], label="No Flooding"),
        mpatches.Patch(color=colors[1], label=f"Only {LABEL_A} – missed by B (FN)"),
        mpatches.Patch(color=colors[2], label=f"Only {LABEL_B} – over-predicted by B (FP)"),
        mpatches.Patch(color=colors[3], label="Both agree (TP)"),
    ]
    ax_map.legend(handles=patches, loc="lower left",
                  framealpha=0.5, facecolor="#111",
                  labelcolor="white", fontsize=8)

    # ── Centre panel: flooded area bar chart ───────────────────────────────
    ax_bar = fig.add_axes([0.54, 0.38, 0.20, 0.52])
    ax_bar.set_facecolor("#1a1a2e")

    bar_keys   = list(areas.keys())
    bar_vals   = list(areas.values())
    bar_colors = ["#2166ac", "#d6604d", "#762a83", "#6baed6", "#fc8d59", "#41ab5d"]

    bars = ax_bar.bar(range(len(bar_keys)), bar_vals,
                      color=bar_colors, edgecolor="#333", width=0.65)
    ax_bar.set_xticks(range(len(bar_keys)))
    ax_bar.set_xticklabels(bar_keys, color="white", fontsize=6.5,
                           rotation=30, ha="right")
    ax_bar.set_ylabel("Area [km²]", color="#aaa", fontsize=8)
    ax_bar.tick_params(axis="y", colors="white")
    ax_bar.set_title("Area statistics", color="white",
                     fontsize=10, fontweight="bold")
    for sp in ax_bar.spines.values():
        sp.set_edgecolor("#444")
    ax_bar.yaxis.grid(True, color="#333", linewidth=0.5)
    ax_bar.set_axisbelow(True)
    for bar, val in zip(bars, bar_vals):
        ax_bar.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(bar_vals) * 0.01,
                    f"{val:.4f}", ha="center", va="bottom",
                    color="white", fontsize=6, fontweight="bold")

    # ── Right panel: metrics table ─────────────────────────────────────────
    ax_tbl = fig.add_axes([0.77, 0.08, 0.22, 0.84])
    ax_tbl.axis("off")
    ax_tbl.set_facecolor("#1a1a2e")
    ax_tbl.set_title(
        f"Performance metrics\n({LABEL_B} vs. {LABEL_A} as reference)",
        color="white", fontsize=10, fontweight="bold", pad=8)

    scalar_metrics = {k: v for k, v in metrics.items()
                      if k not in ("TP", "FP", "FN", "TN")}
    pixel_metrics  = {k: metrics[k] for k in ("TP", "FP", "FN", "TN")}

    # Colour-code scalar metrics: green ≥ 0.7, orange < 0.4, white otherwise
    y = 0.92
    for k, v in scalar_metrics.items():
        color = "#41ab5d" if v >= 0.7 else ("#fc8d59" if v < 0.4 else "white")
        ax_tbl.text(0.05, y, k,          color="#aaa",  fontsize=8.5,
                    transform=ax_tbl.transAxes)
        ax_tbl.text(0.95, y, f"{v:.4f}", color=color,   fontsize=8.5,
                    transform=ax_tbl.transAxes, ha="right", fontweight="bold")
        y -= 0.10

    y -= 0.04
    ax_tbl.text(0.05, y, "── Confusion matrix ──",
                color="#666", fontsize=7.5, transform=ax_tbl.transAxes)
    y -= 0.08
    for k, v in pixel_metrics.items():
        ax_tbl.text(0.05, y, k,        color="#aaa",   fontsize=8.5,
                    transform=ax_tbl.transAxes)
        ax_tbl.text(0.95, y, f"{v:,}", color="white",  fontsize=8.5,
                    transform=ax_tbl.transAxes, ha="right")
        y -= 0.08

    if OUTPUT_PLOT:
        fig.savefig(OUTPUT_PLOT, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"Plot saved to: {OUTPUT_PLOT}")
    else:
        plt.show()
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# 5. Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print(f"\nLoading reference FIM ({LABEL_A}): {PATH_A}")
    data_a, profile_a = load_raster(PATH_A)

    print(f"Loading evaluated FIM ({LABEL_B}): {PATH_B}")
    data_b, profile_b = load_raster(PATH_B)

    # If the two rasters are on different grids, reproject A onto B's grid.
    # B is used as the reference grid throughout (mask comparison, cell area,
    # and plot extent are all derived from B's profile).
    same_grid = (
        profile_a["transform"] == profile_b["transform"]
        and profile_a["width"]  == profile_b["width"]
        and profile_a["height"] == profile_b["height"]
    )
    if not same_grid:
        print("Grids differ – reprojecting FIM A onto the grid of FIM B …")
        data_a = align_to_reference(data_a, profile_a, data_b, profile_b)

    # Build binary flood masks
    mask_a = make_mask(data_a, THRESHOLD)
    mask_b = make_mask(data_b, THRESHOLD)

    # Pixel area of the reference grid [m²]
    cell_area = abs(profile_b["transform"].a * profile_b["transform"].e)

    # Compute metrics (A = reference, B = evaluated)
    areas, metrics, TP, FP, FN = compute_metrics(mask_a, mask_b, cell_area)

    # ── Console summary ────────────────────────────────────────────────────
    print("\n" + "═" * 55)
    print("  FLOODED AREA STATISTICS  (reference grid)")
    print("═" * 55)
    for k, v in areas.items():
        print(f"  {k:<40s}: {v:>10.4f} km²")

    print("\n" + "═" * 55)
    print(f"  PERFORMANCE METRICS  ({LABEL_B} vs. {LABEL_A} as ref.)")
    print("═" * 55)
    for k, v in metrics.items():
        print(f"  {k:<45s}: {v}")
    print()

    # Plot
    plot_results(mask_a, mask_b, areas, metrics, profile_b)


if __name__ == "__main__":
    main()

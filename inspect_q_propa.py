"""
inspect_q_propa.py
========================
Diagnostic plot for per-segment Q from the stage-continuity derivation.

Shows:
  - All segments coloured by Q, with Q value labelled at the midpoint.
  - The gauge segment highlighted.
  - Flow direction arrows (optional).
  - Console report: monotonicity violations, topology gaps.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from shapely.geometry import Point

# ─────────────────────────────────────────────────────────────────────────────
# PATHS – ADJUST HERE
# ─────────────────────────────────────────────────────────────────────────────
CATCHMENT_ID     = "2327"
RESOLUTION_LABEL = "2m"          # "2m" or "0.5m"

_DIR             = Path(f"Catchment_{CATCHMENT_ID}_V5_qArea")
_RES_DIR         = _DIR / RESOLUTION_LABEL
OUT_DIR          = _RES_DIR / "inspect_q_propagation"
OUT_DIR.mkdir(parents=True, exist_ok=True)   # create output directory

# Input files (all as Path objects so .exists() works)
SEGMENTED_NETWORK = _RES_DIR / f"dem_{RESOLUTION_LABEL}_segmented_channel_network.shp"
Q_CSV             = _RES_DIR / f"streamflow_per_segment_{RESOLUTION_LABEL}.csv"
GAUGE_SHP         = _DIR / f"gauge_{CATCHMENT_ID}.shp"

# Optional background (for context only, not required):
_catch_candidates = list(_RES_DIR.glob("*_segment_catchments_vector.shp"))
SEGMENT_CATCH_SHP = _catch_candidates[0] if _catch_candidates else None

# Plot options
LABEL_FONTSIZE = 6
FIGSIZE        = (14, 12)
SHOW_ARROWS    = True
TOPOLOGY_TOL   = 1.0   # metres (LV95)


# ─────────────────────────────────────────────────────────────────────────────
# Topology (identical logic to stage_continuity_q.py)
# ─────────────────────────────────────────────────────────────────────────────

def build_topology(seg_net: gpd.GeoDataFrame, tol: float = 1.0):
    starts = seg_net.geometry.apply(lambda g: Point(g.coords[0]))
    ends   = seg_net.geometry.apply(lambda g: Point(g.coords[-1]))
    hids   = seg_net["HYDROID"].astype(int).values

    downstream_of = {}
    upstream_of   = defaultdict(list)

    for i, hid in enumerate(hids):
        end_pt = ends.iloc[i]
        dists = np.asarray(starts.distance(end_pt).values, dtype=float).copy()
        dists[i] = np.inf
        j = int(np.argmin(dists))
        if dists[j] < tol:
            dn = int(hids[j])
            downstream_of[int(hid)] = dn
            upstream_of[dn].append(int(hid))

    return downstream_of, dict(upstream_of)


def find_gauge_segment(seg_net, gauge_gdf):
    """Finds the HYDROID of the segment closest to the gauge."""
    if seg_net.crs != gauge_gdf.crs:
        gauge_gdf = gauge_gdf.to_crs(seg_net.crs)
    g     = gauge_gdf.geometry.iloc[0]
    dists = seg_net.geometry.distance(g)
    return int(seg_net.loc[dists.idxmin(), "HYDROID"])


# ─────────────────────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────────────────────

def print_report(seg_net, q_map, downstream_of, upstream_of, gauge_hid):
    print(f"\n{'='*60}")
    print(f"  Q-PROPAGATION DIAGNOSTIC REPORT")
    print(f"{'='*60}\n")

    n_total  = len(seg_net)
    n_with_q = sum(1 for h in seg_net["HYDROID"] if q_map.get(int(h), 0) > 0)
    print(f"  Total segments:          {n_total}")
    print(f"  Segments with Q > 0:     {n_with_q}")
    print(f"  Segments with Q = 0:     {n_total - n_with_q}")

    qs    = np.array([q_map.get(int(h), 0) for h in seg_net["HYDROID"]])
    qs_nz = qs[qs > 0]
    if len(qs_nz) > 0:
        print(f"\n  Q statistics (Q > 0 only):")
        print(f"    min:    {qs_nz.min():.3f} m³/s")
        print(f"    max:    {qs_nz.max():.3f} m³/s")
        print(f"    median: {np.median(qs_nz):.3f} m³/s")
        print(f"    mean:   {qs_nz.mean():.3f} m³/s")

    print(f"\n  Gauge segment HYDROID:   {gauge_hid}")
    print(f"  Gauge segment Q:         {q_map.get(gauge_hid, 0):.3f} m³/s")

    n_outlets = n_total - len(downstream_of)
    print(f"\n  Topology:")
    print(f"    Segments with downstream neighbour: {len(downstream_of)}")
    print(f"    Outlets (no downstream):            {n_outlets}")
    n_branches = sum(1 for ups in upstream_of.values() if len(ups) > 1)
    print(f"    Confluences (>1 upstream):          {n_branches}")

    violations = []
    for b_hid, a_hid in downstream_of.items():
        q_b = q_map.get(b_hid, 0)
        q_a = q_map.get(a_hid, 0)
        if q_b > q_a + 1e-6:
            violations.append((b_hid, a_hid, q_b, q_a))

    print(f"\n  Monotonicity check (upstream Q should be <= downstream Q):")
    if not violations:
        print(f"    ✓ no violations")
    else:
        print(f"    ✗ {len(violations)} violations:")
        for b_hid, a_hid, q_b, q_a in violations[:10]:
            print(f"      HYDROID {b_hid} (Q={q_b:.2f}) -> {a_hid} (Q={q_a:.2f})")
        if len(violations) > 10:
            print(f"      ... and {len(violations) - 10} more")

    print(f"\n  Mass balance at confluences (Σ Q_upstream should be <= Q_downstream):")
    mb_violations = []
    for a_hid, ups in upstream_of.items():
        if len(ups) < 2:
            continue
        q_a   = q_map.get(a_hid, 0)
        q_sum = sum(q_map.get(u, 0) for u in ups)
        if q_sum > q_a + 1e-6:
            mb_violations.append((a_hid, ups, q_a, q_sum))
    if not mb_violations:
        print(f"    ✓ no violations")
    else:
        print(f"    ✗ {len(mb_violations)} violations:")
        for a_hid, ups, q_a, q_sum in mb_violations[:5]:
            print(f"      Segment {a_hid} Q={q_a:.2f}, "
                  f"Σ upstream ({ups}) = {q_sum:.2f}")

    print(f"\n  First 10 segments upstream from gauge:")
    cur     = [gauge_hid]
    visited = set()
    step    = 0
    while cur and step < 10:
        next_level = []
        for h in cur:
            if h in visited:
                continue
            visited.add(h)
            print(f"    Step {step}: HYDROID {h:4d}  Q = {q_map.get(h, 0):.3f} m³/s"
                  + (" [GAUGE]" if h == gauge_hid else ""))
            next_level.extend(upstream_of.get(h, []))
        cur  = next_level
        step += 1


# ─────────────────────────────────────────────────────────────────────────────
# Plot
# ─────────────────────────────────────────────────────────────────────────────

def plot_q_network(seg_net, q_map, gauge_hid, seg_catch=None,
                   downstream_of=None, show_arrows=True,
                   label_fontsize=6, figsize=(14, 12), out_path=None):
    fig, ax = plt.subplots(figsize=figsize)

    if seg_catch is not None:
        seg_catch.plot(ax=ax, facecolor="#f5f5f5", edgecolor="#dddddd",
                       linewidth=0.3, zorder=0)

    seg_net       = seg_net.copy()
    seg_net["Q"]  = seg_net["HYDROID"].astype(int).map(q_map).fillna(0.0)

    q_min = max(seg_net["Q"][seg_net["Q"] > 0].min(), 1e-3) if (seg_net["Q"] > 0).any() else 0.1
    q_max = max(seg_net["Q"].max(), q_min * 10)

    from matplotlib.colors import LogNorm
    norm = LogNorm(vmin=q_min, vmax=q_max)
    cmap = plt.get_cmap("viridis")

    for _, row in seg_net.iterrows():
        q     = row["Q"]
        color = cmap(norm(q)) if q > 0 else "#cccccc"
        hid   = int(row["HYDROID"])
        lw    = 3.5 if hid == gauge_hid else 2.0
        xs, ys = row.geometry.xy
        ax.plot(xs, ys, color=color, linewidth=lw,
                solid_capstyle="round", zorder=2)
        if hid == gauge_hid:
            ax.plot(xs, ys, color="red", linewidth=lw + 1.5,
                    solid_capstyle="round", zorder=1, alpha=0.7)

    if show_arrows and downstream_of is not None:
        for _, row in seg_net.iterrows():
            coords = list(row.geometry.coords)
            if len(coords) < 2:
                continue
            idx    = max(1, int(len(coords) * 0.7))
            x0, y0 = coords[idx - 1]
            x1, y1 = coords[idx]
            if np.hypot(x1 - x0, y1 - y0) < 1e-6:
                continue
            ax.annotate(
                "", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color="black",
                                lw=0.5, alpha=0.5),
                zorder=3,
            )

    for _, row in seg_net.iterrows():
        mid   = row.geometry.interpolate(0.5, normalized=True)
        q     = row["Q"]
        hid   = int(row["HYDROID"])
        label = f"{hid}\nQ={q:.2f}"
        ax.annotate(
            label, xy=(mid.x, mid.y),
            fontsize=label_fontsize,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white",
                      ec="gray", lw=0.3, alpha=0.85),
            zorder=4,
        )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Discharge Q [m³/s] (log-scale)", fontsize=10)

    legend_elements = [
        Line2D([0], [0], color="red",     lw=3, label=f"Gauge segment ({gauge_hid})"),
        Line2D([0], [0], color="#cccccc", lw=2, label="Q = 0 (dry)"),
    ]
    ax.legend(handles=legend_elements, loc="lower left", fontsize=9)

    ax.set_title(
        f"Q propagation via stage continuity\n"
        f"Catchment {CATCHMENT_ID} – {RESOLUTION_LABEL}",
        fontsize=12,
    )
    ax.set_xlabel("E [m, LV95]")
    ax.set_ylabel("N [m, LV95]")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"\n  Plot saved: {out_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    missing = []
    if not SEGMENTED_NETWORK.exists():
        missing.append(str(SEGMENTED_NETWORK))
    if not Q_CSV.exists():
        missing.append(str(Q_CSV))
    if not GAUGE_SHP.exists():
        missing.append(str(GAUGE_SHP))
    if missing:
        print("ERROR – files not found:")
        for m in missing:
            print(f"  - {m}")
        return

    print(f"Loading segment network: {SEGMENTED_NETWORK}")
    seg_net = gpd.read_file(SEGMENTED_NETWORK)
    print(f"  {len(seg_net)} segments")

    print(f"Loading Q CSV: {Q_CSV}")
    q_df  = pd.read_csv(Q_CSV)
    q_map = dict(zip(q_df["HYDROID"].astype(int),
                     q_df["streamflow"].astype(float)))
    print(f"  {len(q_map)} Q entries")

    print(f"Loading gauge: {GAUGE_SHP}")
    gauge = gpd.read_file(GAUGE_SHP)

    seg_catch = None
    if SEGMENT_CATCH_SHP is not None and SEGMENT_CATCH_SHP.exists():
        seg_catch = gpd.read_file(SEGMENT_CATCH_SHP)
        if seg_catch.crs != seg_net.crs:
            seg_catch = seg_catch.to_crs(seg_net.crs)

    downstream_of, upstream_of = build_topology(seg_net, tol=TOPOLOGY_TOL)
    gauge_hid = find_gauge_segment(seg_net, gauge)

    print_report(seg_net, q_map, downstream_of, upstream_of, gauge_hid)

    plot_path = OUT_DIR / f"q_propagation_{RESOLUTION_LABEL}.png"
    plot_q_network(
        seg_net, q_map, gauge_hid,
        seg_catch=seg_catch,
        downstream_of=downstream_of,
        show_arrows=SHOW_ARROWS,
        label_fontsize=LABEL_FONTSIZE,
        figsize=FIGSIZE,
        out_path=plot_path,
    )


if __name__ == "__main__":
    main()
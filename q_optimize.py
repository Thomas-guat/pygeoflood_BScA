"""
q_optimize.py
==============
Optimises custom_Q for PyGeoFlood by maximising the Critical Success Index
(CSI = TP / (TP + FP + FN), identical to IoU / Jaccard) against a reference
inundation map.

Optionally, a pluvial FIM (e.g. from fill_spill_merge) can be combined with
the fluvial FIM as a fixed background, so that the optimisation targets the
total inundation (fluvial ∪ pluvial). This is appropriate when the reference
hazard map includes both processes (typical for Swiss hazard maps).

Strategy (hybrid):
  1. Coarse grid points (log-spaced) → identify the shape of the CSI(Q) curve
  2. Brent optimisation (scipy) on a narrow interval around the coarse maximum
  3. Cache prevents duplicate expensive evaluations
  4. Diagnostic plot CSI(Q) is saved to disk

Usage:
    from q_optimizer import optimize_Q
    best_Q, history = optimize_Q(pgf, ref_tif, paths, output_dir,
                                 q_min=1.0, q_max=500.0,
                                 pluvial_fim_tif="...")  # optional
"""

from __future__ import annotations
from pathlib import Path
import csv

import numpy as np
import rasterio as rio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar


# ─────────────────────────────────────────────────────────────────────────────
# CSI / IoU
# ─────────────────────────────────────────────────────────────────────────────

def compute_csi_from_arrays(pgf_mask: np.ndarray,
                            ref_mask: np.ndarray) -> dict:
    """Compute CSI, PC, Hit Rate (POD), Bias Ratio, FAR from two boolean masks."""
    tp = int(np.sum( pgf_mask &  ref_mask))
    fp = int(np.sum( pgf_mask & ~ref_mask))
    fn = int(np.sum(~pgf_mask &  ref_mask))
    tn = int(np.sum(~pgf_mask & ~ref_mask))
    total = tp + fp + fn + tn

    csi  = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    pc   = (tp + tn) / total   if total           > 0 else 0.0   # Proportion Correct
    pod  = tp / (tp + fn)      if (tp + fn)       > 0 else 0.0   # Hit Rate
    bias = (tp + fp) / (tp + fn) if (tp + fn)     > 0 else 0.0   # Bias Ratio
    far  = fp / (tp + fp)      if (tp + fp)       > 0 else 0.0

    return {"csi": csi, "pc": pc, "pod": pod, "bias": bias, "far": far,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _read_mask(tif_path: str, threshold: float = 0.0) -> tuple[np.ndarray, tuple]:
    """Read a raster and return (boolean mask, shape)."""
    with rio.open(tif_path) as s:
        arr = s.read(1).astype("float32")
        nd = s.nodata if s.nodata is not None else -9999
    mask = (arr > threshold) & (arr != nd) & np.isfinite(arr)
    return mask, arr.shape


# ─────────────────────────────────────────────────────────────────────────────
# Resampler (align to common grid)
# ─────────────────────────────────────────────────────────────────────────────

def _resample_to_reference(input_tif: str, ref_tif: str, output_tif: str) -> str:
    """Resample input_tif to the grid of ref_tif."""
    from rasterio.warp import reproject, Resampling

    with rio.open(ref_tif) as ref:
        dst_crs       = ref.crs
        dst_transform = ref.transform
        dst_w, dst_h  = ref.width, ref.height
        dst_nodata    = ref.nodata if ref.nodata is not None else -9999

    with rio.open(input_tif) as src:
        dst = np.full((dst_h, dst_w), dst_nodata, dtype="float32")
        reproject(
            source=rio.band(src, 1), destination=dst,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=dst_transform, dst_crs=dst_crs,
            resampling=Resampling.nearest,
        )
        meta = src.meta.copy()
        meta.update(crs=dst_crs, transform=dst_transform,
                    width=dst_w, height=dst_h,
                    nodata=dst_nodata, dtype="float32")
    with rio.open(output_tif, "w", **meta) as out:
        out.write(dst, 1)
    return output_tif


# ─────────────────────────────────────────────────────────────────────────────
# Evaluator: one Q → CSI  (with cache, optionally + pluvial)
# ─────────────────────────────────────────────────────────────────────────────

class QEvaluator:
    """
    Encapsulates a single Q evaluation:
      Q  →  calculate_flood_stage  →  inundate (fluvial)
      optionally combined with a fixed pluvial FIM
      →  CSI against reference

    A cache (dict) prevents identical Q values (rounded to 2 decimal places)
    from being evaluated more than once.
    """

    def __init__(self,
                 pgf,
                 paths: dict,
                 ref_tif_on_pgf_grid: str,
                 work_dir: Path,
                 pluvial_mask: np.ndarray | None = None,
                 pgf_threshold: float = 0.0,
                 ref_threshold: float = 0.0,
                 verbose: bool = True):
        self.pgf            = pgf
        self.paths          = paths          # dict: src, hand, seg_catch
        self.ref_tif        = ref_tif_on_pgf_grid
        self.work_dir       = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.pluvial_mask   = pluvial_mask   # boolean mask on PGF grid (or None)
        self.pgf_threshold  = pgf_threshold
        self.ref_threshold  = ref_threshold
        self.verbose        = verbose
        self.cache: dict[float, dict] = {}
        self.history: list[dict] = []

        # Pre-compute reference mask once
        ref_mask, ref_shape = _read_mask(self.ref_tif, threshold=self.ref_threshold)
        self.ref_mask  = ref_mask
        self.ref_shape = ref_shape

        if self.pluvial_mask is not None:
            if self.pluvial_mask.shape != ref_shape:
                raise ValueError(
                    f"Pluvial mask shape {self.pluvial_mask.shape} does not match "
                    f"reference grid shape {ref_shape}."
                )
            n_pluv = int(np.sum(self.pluvial_mask))
            print(f"  Pluvial active: {n_pluv} pixels as fixed background inundation")

    def evaluate(self, Q: float) -> dict:
        Q   = float(Q)
        key = round(Q, 2)
        if key in self.cache:
            return self.cache[key]

        # Per-Q file paths
        tag        = f"Q{Q:08.2f}".replace(".", "p")
        stage_path = str(self.work_dir / f"_opt_stage_{tag}")
        fim_path   = str(self.work_dir / f"_opt_fim_{tag}")

        # 1. Compute flood stage
        self.pgf.calculate_flood_stage(
            custom_src=self.paths["src"],
            custom_path=stage_path,
            custom_Q=Q,
        )

        # 2. Fluvial inundation
        self.pgf.inundate(
            custom_hand=self.paths["hand"],
            custom_flood_stage=stage_path,
            custom_segment_catchments_raster=self.paths["seg_catch"],
            custom_path=fim_path,
        )

        # 3. Read fluvial mask
        fluvial_mask, fluvial_shape = _read_mask(
            f"{fim_path}.tif", threshold=self.pgf_threshold
        )

        if fluvial_shape != self.ref_shape:
            raise ValueError(
                f"Fluvial FIM grid {fluvial_shape} does not match "
                f"reference grid {self.ref_shape}. "
                f"Ensure that pgf_fim_reference_grid and the FIM produced "
                f"during optimisation share the same grid."
            )

        # 4. Combine with pluvial mask (logical OR)
        if self.pluvial_mask is not None:
            pgf_mask = fluvial_mask | self.pluvial_mask
        else:
            pgf_mask = fluvial_mask

        # 5. Compute metrics
        metrics = compute_csi_from_arrays(pgf_mask, self.ref_mask)
        metrics["Q"]        = Q
        metrics["fim_path"] = f"{fim_path}.tif"

        # Diagnostic: share of TP that comes exclusively from pluvial component
        if self.pluvial_mask is not None:
            tp_pluv_only = int(np.sum(self.pluvial_mask & ~fluvial_mask & self.ref_mask))
            tp_total = metrics["tp"]
            metrics["tp_share_pluvial_only"] = (
                tp_pluv_only / tp_total if tp_total > 0 else 0.0
            )

        self.cache[key] = metrics
        self.history.append(metrics)

        if self.verbose:
            extra = ""
            if self.pluvial_mask is not None:
                extra = (f"  [TP share pluvial only: "
                         f"{metrics['tp_share_pluvial_only']*100:.1f}%]")
            print(f"  Q = {Q:8.2f} m³/s  →  CSI = {metrics['csi']:.4f}  "
                  f"(PC={metrics['pc']:.3f}  HitRate={metrics['pod']:.3f}  "
                  f"Bias={metrics['bias']:.3f}){extra}")
        return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostic plot
# ─────────────────────────────────────────────────────────────────────────────

def _plot_history(history: list[dict], best_Q: float, output_png: str,
                  with_pluvial: bool = False) -> None:
    """Plot CSI, Proportion Correct, Hit Rate, and Bias Ratio over Q in one figure."""
    if not history:
        return
    h    = sorted(history, key=lambda d: d["Q"])
    Q    = [d["Q"]    for d in h]
    csi  = [d["csi"]  for d in h]
    pc   = [d["pc"]   for d in h]
    pod  = [d["pod"]  for d in h]
    bias = [d["bias"] for d in h]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(Q, csi,  "o-", color="#9C27B0", linewidth=2, markersize=7,
            label="CSI (optimisation target)")
    ax.plot(Q, pc,   "s-", color="#4CAF50", linewidth=2, markersize=6,
            label="PC")
    ax.plot(Q, pod,  "^-", color="#2196F3", linewidth=2, markersize=6,
            label="Hit Rate")
    ax.plot(Q, bias, "D-", color="#FF9800", linewidth=2, markersize=6,
            label="Bias Ratio")
    ax.axhline(1.0, color="#FF9800", linestyle="--", linewidth=0.8,
               alpha=0.5)                      # reference line: unbiased
    ax.axvline(best_Q, color="black", linestyle=":", linewidth=1.5,
               label=f"Q* = {best_Q:.1f} m³/s")
    ax.set_xlabel("Q [m³/s]")
    ax.set_ylabel("Metric")
    ax.set_ylim(0, max(1.05, max(bias) * 1.1))
    title_extra = (" (fluvial ∪ pluvial vs. hazard map)" if with_pluvial
                   else " (fluvial vs. hazard map)")
    ax.set_title("Q Optimisation: Metrics over Tested Discharge Values" + title_extra)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    if max(Q) / max(min(Q), 0.1) > 50:
        ax.set_xscale("log")
    plt.tight_layout()
    plt.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Diagnostic plot → {output_png}")


# ─────────────────────────────────────────────────────────────────────────────
# Main function
# ─────────────────────────────────────────────────────────────────────────────

def optimize_Q(
    pgf,
    ref_inundation_tif: str,
    pgf_fim_reference_grid: str,
    paths: dict,
    output_dir: str,
    q_min: float = 1.0,
    q_max: float = 500.0,
    coarse_points: int = 7,
    brent_xatol: float = 1.0,
    brent_maxiter: int = 15,
    pgf_threshold: float = 0.0,
    ref_threshold: float = 0.0,
    pluvial_fim_tif: str | None = None,
    pluvial_threshold: float = 0.0,
) -> tuple[float, list[dict]]:
    """
    Find the custom_Q that maximises CSI(PGF, reference).

    Parameters
    ----------
    pgf : pyGeoFlood
        Already-initialised PyGeoFlood instance.
    ref_inundation_tif : str
        Reference inundation raster (rasterised HQ100 hazard map).
        Will be resampled to the PGF grid here.
    pgf_fim_reference_grid : str
        A PGF FIM output that defines the target grid.
    paths : dict
        {"src": <SRC CSV>, "hand": <HAND TIF>, "seg_catch": <segment catchments TIF>}
    output_dir : str
        Directory for intermediate files and the diagnostic plot.
    q_min, q_max : float
        Search interval in m³/s.
    coarse_points : int
        Number of log-spaced coarse grid points.
    brent_xatol : float
        Brent tolerance in m³/s.
    brent_maxiter : int
        Maximum iterations for Brent.
    pgf_threshold, ref_threshold : float
        Depth thresholds in metres.
    pluvial_fim_tif : str, optional
        Path to a pluvial FIM (e.g. fill_spill_merge output).
        Will be resampled to the PGF grid and combined with the fluvial FIM
        in every iteration (logical OR).
    pluvial_threshold : float
        Depth threshold for the pluvial mask [m].

    Returns
    -------
    best_Q   : float
    history  : list[dict]
    """
    out      = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    work_dir = out / "_q_opt_tmp"

    # Resample reference to PGF grid (once)
    print(f"\n[Q-OPT 1/3] Resampling reference to PGF grid ...")
    ref_on_grid = str(out / "ref_on_pgf_grid.tif")
    _resample_to_reference(ref_inundation_tif, pgf_fim_reference_grid, ref_on_grid)

    # Resample pluvial FIM (optional) to PGF grid and read as mask
    pluvial_mask = None
    if pluvial_fim_tif is not None:
        if not Path(pluvial_fim_tif).exists():
            raise ValueError(f"Pluvial FIM not found: {pluvial_fim_tif}")
        print(f"  Resampling pluvial FIM to PGF grid: {pluvial_fim_tif}")
        pluv_on_grid = str(out / "pluvial_on_pgf_grid.tif")
        _resample_to_reference(pluvial_fim_tif, pgf_fim_reference_grid, pluv_on_grid)
        pluvial_mask, _ = _read_mask(pluv_on_grid, threshold=pluvial_threshold)
        print(f"  Pluvial pixels on grid: {int(np.sum(pluvial_mask))}")

    evaluator = QEvaluator(
        pgf=pgf,
        paths=paths,
        ref_tif_on_pgf_grid=ref_on_grid,
        work_dir=work_dir,
        pluvial_mask=pluvial_mask,
        pgf_threshold=pgf_threshold,
        ref_threshold=ref_threshold,
    )

    # ── Step 1: coarse log-spaced grid search ─────────────────────────────────
    print(f"\n[Q-OPT 2/3] Coarse search with {coarse_points} log-spaced Q values "
          f"in [{q_min}, {q_max}] m³/s ...")
    q_coarse      = np.geomspace(max(q_min, 0.1), q_max, coarse_points)
    coarse_results = [evaluator.evaluate(float(q)) for q in q_coarse]
    csi_coarse    = [r["csi"] for r in coarse_results]
    i_max         = int(np.argmax(csi_coarse))

    a = float(q_coarse[max(0, i_max - 1)])
    b = float(q_coarse[min(len(q_coarse) - 1, i_max + 1)])
    print(f"  → Coarse maximum: Q ≈ {q_coarse[i_max]:.2f}  "
          f"(CSI = {csi_coarse[i_max]:.4f})")
    print(f"  → Brent interval: [{a:.2f}, {b:.2f}] m³/s")

    if i_max == 0:
        print(f"  ⚠  Optimum at LOWER bound – consider reducing q_min.")
    if i_max == len(q_coarse) - 1:
        print(f"  ⚠  Optimum at UPPER bound – consider increasing q_max.")

    # ── Step 2: Brent refinement ──────────────────────────────────────────────
    print(f"\n[Q-OPT 3/3] Brent refinement "
          f"(xatol={brent_xatol}, maxiter={brent_maxiter}) ...")

    def neg_csi(Q):
        return -evaluator.evaluate(float(Q))["csi"]

    if a < b:
        result = minimize_scalar(
            neg_csi,
            bounds=(a, b),
            method="bounded",
            options={"xatol": brent_xatol, "maxiter": brent_maxiter},
        )
        best_Q   = float(result.x)
        best_csi = -float(result.fun)
    else:
        best_Q   = a
        best_csi = csi_coarse[i_max]

    # Keep coarse maximum if it beats the Brent result
    if csi_coarse[i_max] > best_csi:
        best_Q   = float(q_coarse[i_max])
        best_csi = csi_coarse[i_max]

    print(f"\n{'='*60}")
    print(f"OPTIMAL Q FOUND")
    print(f"{'='*60}")
    print(f"  Q*          = {best_Q:.2f} m³/s")
    print(f"  CSI*        = {best_csi:.4f}")
    print(f"  Mode        = {'fluvial ∪ pluvial' if pluvial_mask is not None else 'fluvial only'}")
    print(f"  Evaluations = {len(evaluator.history)}")
    print(f"{'='*60}")

    # Diagnostic plot
    _plot_history(
        evaluator.history, best_Q,
        str(out / "q_optimization_curve.png"),
        with_pluvial=(pluvial_mask is not None),
    )

    # Summary CSV
    csv_path = out / "q_optimization_history.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        header = ["Q", "CSI", "PC", "HitRate", "BiasRatio", "FAR", "TP", "FP", "FN", "TN"]
        if pluvial_mask is not None:
            header.append("TP_share_pluvial_only")
        w.writerow(header)
        for r in sorted(evaluator.history, key=lambda d: d["Q"]):
            row = [
                f"{r['Q']:.2f}",    f"{r['csi']:.4f}",
                f"{r['pc']:.4f}",   f"{r['pod']:.4f}",
                f"{r['bias']:.4f}", f"{r['far']:.4f}",
                r["tp"], r["fp"], r["fn"], r["tn"],
            ]
            if pluvial_mask is not None:
                row.append(f"{r.get('tp_share_pluvial_only', 0.0):.4f}")
            w.writerow(row)
    print(f"  History CSV → {csv_path}")

    return best_Q, evaluator.history
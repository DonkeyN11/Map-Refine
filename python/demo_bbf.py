#!/usr/bin/env python3
"""
Demo: Binary Bayes Filter for Road Network Topology Repair
===========================================================

Demonstrates the full BBF pipeline on:
  1. A synthetic grid experiment (parameter sweeps, recovery analysis).
  2. Real Haikou OSM data (parsing, segment statistics).
  3. Satellite prior integration (SMP model wrapper).
  4. Trajectory processing with simulated data.

Usage:
    python prototype/demo_bbf.py --mode synthetic   (default, quick)
    python prototype/demo_bbf.py --mode osm          (Haikou OSM stats)
    python prototype/demo_bbf.py --mode sweep        (parameter sweep)
    python prototype/demo_bbf.py --mode satellite    (SMP SatellitePrior)

Outputs are saved to prototype/demo_output/.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Add prototype to path for bbf import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bbf import (
    BinaryBayesFilter,
    ExperimentResult,
    RoadSegment,
    SatellitePrior,
    _log_odds,
    _sigmoid,
    haversine_distance,
    run_parameter_sweep,
    run_synthetic_experiment,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROTOTYPE_DIR = PROJECT_ROOT / "prototype"
OUTPUT_DIR = PROTOTYPE_DIR / "demo_output"
CHECKPOINT_DIR = PROTOTYPE_DIR / "checkpoints"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger("demo_bbf")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ===================================================================
# Demo Modes
# ===================================================================

def demo_synthetic(args: argparse.Namespace) -> None:
    """Run synthetic grid experiment and save detailed results.

    Pipeline:
        1. Generate 12x12 Manhattan grid (264 segments).
        2. Delete 20% of segments.
        3. Simulate GPS trajectories traversing all true roads.
        4. Run BBF with synthetic satellite prior.
        5. Print summary and save posterior distribution.

    Args:
        args: CLI arguments.
    """
    logger.info("=" * 60)
    logger.info("DEMO: Synthetic Grid Experiment")
    logger.info("=" * 60)

    result = run_synthetic_experiment(
        n_rows=args.rows,
        n_cols=args.cols,
        spacing_deg=args.spacing,
        delete_frac=args.delete_frac,
        n_trajs=args.n_trajs,
        pts_per_traj=args.pts_per_traj,
        noise_sigma_m=args.noise_sigma,
        spatial_sigma=args.spatial_sigma,
        prior=args.prior,
        hi=0.9,
        lo=0.1,
        seed=args.seed,
    )

    print("\n" + result.summary())

    # Save detailed results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "synthetic_result.json"
    with open(out_path, "w") as f:
        json.dump(result.__dict__, f, indent=2)
    logger.info("Saved result to %s", out_path)

    # Print posterior distribution summary
    print("\n=== Posterior Distribution ===")
    print(f"  hi threshold (0.90): {result.n_insertions:>4d} insertions")
    print(f"  lo threshold (0.10): {result.n_deletions_detected:>4d} deletions")
    print(f"  ambiguous:           {result.n_unchanged:>4d} unchanged")
    print(f"  Recovery rate:       {result.recovery_rate:.1%}")
    print(f"  False positive rate: {result.false_positive_rate:.1%}")
    print(f"  RMSE:                {result.rmse:.4f}")

    # Summary stats
    n_confirmed = result.n_insertions
    n_removed = result.n_deletions_detected
    logger.info(
        "Recovery: %d/%d (%.1f%%) | FPR: %.1f%% | RMSE: %.4f",
        result.n_recovered, result.n_deleted,
        result.recovery_rate * 100,
        result.false_positive_rate * 100,
        result.rmse,
    )


def demo_osm(args: argparse.Namespace) -> None:
    """Load Haikou OSM, show statistics, and optionally run BBF.

    Args:
        args: CLI arguments.
    """
    logger.info("=" * 60)
    logger.info("DEMO: Haikou OSM Parsing & Analysis")
    logger.info("=" * 60)

    # Resolve OSM path
    osm_path = args.osm_path
    if not osm_path:
        # Try default paths
        candidates = [
            DATA_DIR / "hainan-gaode-init.osm",
            DATA_DIR / "hainan.net.xml",
        ]
        for p in candidates:
            if p.exists():
                osm_path = str(p)
                break
        if not osm_path:
            logger.error("No OSM file found. Specify --osm-path or place file in data/.")
            sys.exit(1)

    logger.info("Loading OSM: %s", osm_path)
    logger.info("  This may take a moment for large files...")

    t0 = time.perf_counter()
    bbf = BinaryBayesFilter.from_osm(
        osm_path,
        prior=args.prior,
        max_segments=args.max_segments,
    )
    elapsed = time.perf_counter() - t0

    n_total = len(bbf.segments)
    logger.info("Loaded %d segments in %.1f s", n_total, elapsed)

    if n_total == 0:
        logger.warning("No segments loaded — check OSM format and highway tags.")
        return

    # --- Statistics ---
    state = bbf.get_map_state()
    posteriors = list(state.values())

    print(f"\n=== Haikou OSM Analysis ===")
    print(f"  File:              {osm_path}")
    print(f"  Segments loaded:   {n_total}")
    print(f"  Load time:         {elapsed:.1f} s")
    print(f"  Prior probability: {args.prior:.2f}")
    print(f"  Posterior stats:")
    print(f"    Mean:            {np.mean(posteriors):.4f}")
    print(f"    Std:             {np.std(posteriors):.4f}")
    print(f"    Min:             {min(posteriors):.4f}")
    print(f"    Max:             {max(posteriors):.4f}")

    # --- Geometry stats ---
    lengths = []
    for seg in bbf.segments.values():
        if len(seg.geometry) >= 2:
            total_len = 0.0
            for i in range(len(seg.geometry) - 1):
                total_len += haversine_distance(
                    seg.geometry[i][0], seg.geometry[i][1],
                    seg.geometry[i + 1][0], seg.geometry[i + 1][1],
                )
            lengths.append(total_len)

    if lengths:
        print(f"  Segment length (m):")
        print(f"    Mean:            {np.mean(lengths):.1f}")
        print(f"    Median:          {np.median(lengths):.1f}")
        print(f"    Min:             {min(lengths):.1f}")
        print(f"    Max:             {max(lengths):.1f}")
        print(f"    Total road km:   {sum(lengths) / 1000:.1f}")

    # --- Save segment inventory ---
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    seg_list = []
    for sid, seg in bbf.segments.items():
        seg_list.append({
            "id": sid,
            "n_geometry_points": len(seg.geometry),
            "prior": seg.prior,
            "posterior": seg.posterior,
            "log_odds": seg.log_odds,
        })
    seg_list.sort(key=lambda x: x["id"])

    out_path = OUTPUT_DIR / "haikou_segments.json"
    with open(out_path, "w") as f:
        json.dump(seg_list, f, indent=2)
    logger.info("Saved segment inventory to %s", out_path)

    # --- Simulate BBF update on Haikou segments ---
    if args.simulate:
        _simulate_haikou_bbf(bbf, args)


def _simulate_haikou_bbf(bbf: BinaryBayesFilter, args: argparse.Namespace) -> None:
    """Run BBF with simulated trajectories on the Haikou network.

    Creates synthetic trajectories along a subset of segments and runs
    the filter to demonstrate belief updates.

    Args:
        bbf: Populated BBF instance.
        args: CLI arguments.
    """
    logger.info("--- Simulating BBF on Haikou segments ---")

    # Pick a subset of segments for simulated trajectories
    all_ids = list(bbf.segments.keys())
    n_sim = min(args.simulate_segments or 50, len(all_ids))
    sim_ids = all_ids[:n_sim]

    # Build synthetic trajectories from segment geometries
    trajectories = []
    for sid in sim_ids:
        seg = bbf.segments[sid]
        geo = seg.geometry
        if len(geo) < 2:
            continue

        # Sample points along the segment
        n_pts = min(10, len(geo) * 2)
        traj = []
        for i in range(n_pts):
            frac = i / max(n_pts - 1, 1)
            idx_float = frac * (len(geo) - 1)
            idx_a = int(idx_float)
            idx_b = min(idx_a + 1, len(geo) - 1)
            t = idx_float - idx_a
            lat = geo[idx_a][0] * (1 - t) + geo[idx_b][0] * t
            lon = geo[idx_a][1] * (1 - t) + geo[idx_b][1] * t
            tw = 0.95  # high trustworthiness for simulated trajectory
            traj.append((lat, lon, tw))
        trajectories.append(traj)

    logger.info(
        "Simulated %d trajectories (%d pts each)",
        len(trajectories), len(trajectories[0]) if trajectories else 0,
    )

    # Run BBF without satellite prior to isolate trajectory evidence
    total_updates = 0
    for i, traj in enumerate(trajectories):
        updates = bbf.process_trajectory(traj, prior=None, radius=25.0, max_segments=3)
        total_updates += updates

    logger.info("Total updates: %d", total_updates)

    # Check posterior changes
    n_changed = 0
    for sid, seg in bbf.segments.items():
        if seg.num_updates > 0:
            n_changed += 1

    # Stats for updated segments
    updated_posteriors = [
        seg.posterior for seg in bbf.segments.values() if seg.num_updates > 0
    ]

    print(f"\n=== BBF Simulation on Haikou (simulated trajectories) ===")
    print(f"  Simulated segments:    {n_sim}")
    print(f"  Trajectories created:  {len(trajectories)}")
    print(f"  Segments updated:      {n_changed}")
    print(f"  Total segment updates: {total_updates}")
    if updated_posteriors:
        print(f"  Updated segment posteriors:")
        print(f"    Mean:  {np.mean(updated_posteriors):.4f}")
        print(f"    Std:   {np.std(updated_posteriors):.4f}")
        print(f"    Min:   {min(updated_posteriors):.4f}")
        print(f"    Max:   {max(updated_posteriors):.4f}")

    insertions, deletions, unchanged = bbf.detect_changes(hi=0.9, lo=0.1)
    print(f"  After BBF:")
    print(f"    Confirmed (>0.9):  {len(insertions)}")
    print(f"    Flagged (<0.1):    {len(deletions)}")
    print(f"    Unchanged:         {len(unchanged)}")

    # Save updated state
    state_path = OUTPUT_DIR / "haikou_bbf_state.json"
    bbf.save(str(state_path))


def demo_sweep(args: argparse.Namespace) -> None:
    """Run parameter sweep experiment.

    Explores how BBF performance varies with key parameters:
      - Number of trajectories
      - GPS noise level
      - Segment deletion fraction

    Args:
        args: CLI arguments.
    """
    logger.info("=" * 60)
    logger.info("DEMO: Parameter Sweep")
    logger.info("=" * 60)

    base_config = {
        "n_rows": args.rows,
        "n_cols": args.cols,
        "spacing_deg": args.spacing,
        "delete_frac": 0.2,
        "n_trajs": 30,
        "pts_per_traj": 15,
        "noise_sigma_m": 4.0,
        "spatial_sigma": 15.0,
        "prior": 0.5,
        "hi": 0.9,
        "lo": 0.1,
        "seed": 42,
    }

    param_configs = {
        "n_trajs": {
            "values": [5, 10, 20, 40, 80],
            "description": "Number of trajectories processed",
        },
        "noise_sigma_m": {
            "values": [1.0, 2.0, 4.0, 8.0, 16.0],
            "description": "GPS noise sigma (metres)",
        },
        "delete_frac": {
            "values": [0.1, 0.2, 0.3, 0.4, 0.5],
            "description": "Fraction of segments deleted",
        },
    }

    all_results: Dict[str, List[Dict]] = {}

    for param_name, config in param_configs.items():
        logger.info("\n--- Sweeping: %s ---", param_name)
        results = run_parameter_sweep(
            base_config,
            vary_key=param_name,
            values=config["values"],
        )
        all_results[param_name] = results

        # Pretty-print
        print(f"\n  Parameter: {param_name}  ({config['description']})")
        print(f"  {'Value':>10s}  {'Recovery':>10s}  {'FPR':>8s}  {'RMSE':>8s}")
        print(f"  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*8}")
        for r in results:
            val = r[param_name]
            rr = r["recovery_rate"]
            fpr = r["false_positive_rate"]
            rmse = r["rmse"]
            print(f"  {val:>10}  {rr:>9.1%}  {fpr:>7.1%}  {rmse:>8.4f}")

    # Save all sweep results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "sweep_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("Saved sweep results to %s", out_path)


def demo_satellite(args: argparse.Namespace) -> None:
    """Demonstrate SatellitePrior integration.

    Loads the SMP model checkpoint (if available) and tests road
    probability queries. Falls back to synthetic mode if no checkpoint.

    Args:
        args: CLI arguments.
    """
    logger.info("=" * 60)
    logger.info("DEMO: Satellite Prior (SMP Model)")
    logger.info("=" * 60)

    # Find checkpoint
    checkpoint = None
    if args.checkpoint:
        cp = Path(args.checkpoint)
        if cp.exists():
            checkpoint = str(cp)

    if not checkpoint:
        # Look in default locations
        for p in sorted(CHECKPOINT_DIR.glob("*.pth")):
            if "haikou" in p.name or "deepglobe" in p.name:
                checkpoint = str(p)
                break

    if checkpoint:
        logger.info("Using checkpoint: %s", checkpoint)
    else:
        logger.info("No checkpoint found — using synthetic fallback mode")

    # Test bounds (e.g., Haikou area)
    tile_bounds = (19.9, 110.1, 20.1, 110.4)  # lat_min, lon_min, lat_max, lon_max

    # Create satellite prior
    prior = SatellitePrior(
        checkpoint_path=checkpoint,
        tile_bounds=tile_bounds,
        tile_size=(512, 512),
        device="cpu",
    )

    mode_str = "MODEL (SMP)" if not prior.fallback else "FALLBACK (synthetic)"
    print(f"\n=== SatellitePrior [{mode_str}] ===")

    # Test queries at various points
    test_points = [
        (20.02, 110.30, "in-tile"),
        (20.05, 110.20, "in-tile"),
        (20.00, 110.15, "in-tile"),
    ]

    print(f"  Tile bounds: {tile_bounds}")
    print(f"  Tile size:   {prior.tile_size}")
    print()

    for lat, lon, label in test_points:
        p_road = prior.query(lat, lon)
        print(f"  ({lat:.4f}, {lon:.4f})  [{label}]:  p_road = {p_road:.4f}")

    # Batch query test
    batch_points = [(20.01 + i * 0.005, 110.20 + j * 0.005)
                    for i in range(5) for j in range(5)]
    probs = prior.query_batch(batch_points)
    print(f"\n  Batch query: {len(batch_points)} points")
    print(f"    Mean:      {np.mean(probs):.4f}")
    print(f"    Std:       {np.std(probs):.4f}")
    print(f"    Min:       {np.min(probs):.4f}")
    print(f"    Max:       {np.max(probs):.4f}")

    if prior.fallback:
        print("\n  Note: Using synthetic fallback. Train an SMP model")
        print("  and provide a checkpoint for real satellite inference.")


# ===================================================================
# CLI
# ===================================================================

def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BBF Demo — Road Network Topology Repair",
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["synthetic", "osm", "sweep", "satellite", "all"],
        default="synthetic",
        help="Demo mode (default: synthetic)",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--verbose", "-v", action="store_true", help="Debug logging")

    # Synthetic experiment params
    parser.add_argument("--rows", type=int, default=10, help="Grid rows")
    parser.add_argument("--cols", type=int, default=10, help="Grid columns")
    parser.add_argument("--spacing", type=float, default=0.001, help="Grid spacing (deg)")
    parser.add_argument("--delete-frac", type=float, default=0.2, help="Delete fraction")
    parser.add_argument("--n-trajs", type=int, default=30, help="Number of trajectories")
    parser.add_argument("--pts-per-traj", type=int, default=15, help="Points per traj")
    parser.add_argument("--noise-sigma", type=float, default=4.0, help="GPS noise (m)")
    parser.add_argument("--spatial-sigma", type=float, default=15.0, help="Spatial sigma (m)")
    parser.add_argument("--prior", type=float, default=0.5, help="Prior probability")

    # OSM params
    parser.add_argument("--osm-path", type=str, default=None, help="Path to .osm")
    parser.add_argument("--max-segments", type=int, default=None, help="Limit import")
    parser.add_argument("--simulate", action="store_true", help="Run BBF sim on OSM")
    parser.add_argument("--simulate-segments", type=int, default=50,
                        help="Segments for simulation")

    # Satellite params
    parser.add_argument("--checkpoint", type=str, default=None, help="SMP checkpoint path")

    return parser.parse_args(argv[1:])


def _main(argv: Optional[Sequence[str]] = None) -> None:
    if argv is None:
        argv = sys.argv
    args = _parse_args(argv)

    if args.verbose:
        logging.getLogger("bbf").setLevel(logging.DEBUG)
        logging.getLogger("demo_bbf").setLevel(logging.DEBUG)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    modes = {
        "synthetic": demo_synthetic,
        "osm": demo_osm,
        "sweep": demo_sweep,
        "satellite": demo_satellite,
    }

    if args.mode == "all":
        for name, fn in modes.items():
            print(f"\n{'#' * 60}")
            print(f"# Mode: {name}")
            print(f"{'#' * 60}")
            fn(args)
    else:
        modes[args.mode](args)

    logger.info("Demo complete. Outputs in %s", OUTPUT_DIR)


if __name__ == "__main__":
    _main()

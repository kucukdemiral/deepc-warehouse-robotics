"""Command-line interface providing one documented command each for:
- `demo`: Run the nominal autonomous warehouse navigation demo and save telemetry
- `benchmark`: Run the full staged verification and benchmark suite
- `render`: Render the 45-60s 1080p 30fps MP4 video from logged telemetry
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import pickle
import sys

from .benchmarks import run_full_benchmark_suite
from .config import SimulationScenarioConfig
from .renderer import render_mission_mp4
from .simulator import FaultInjectionConfig, SimulationRunLog, run_warehouse_mission
from .theory_and_uncertainty import run_theory_verification_suite


def cmd_demo(out_dir: Path, seed: int = 42) -> SimulationRunLog:
    print(f"[demo] Running nominal Koopman-DeePC 3D warehouse mission (seed={seed})...")
    cfg = SimulationScenarioConfig(seed=seed)
    faults = FaultInjectionConfig(controller_type="koopman_deepc")
    run_log = run_warehouse_mission(
        cfg,
        faults=faults,
        scenario_name="nominal_warehouse_demo",
        record_lidar_snapshots=True,
    )
    saved = run_log.save_telemetry(out_dir, prefix="demo")
    cache_path = out_dir / "demo_run_log.pkl"
    with cache_path.open("wb") as f:
        pickle.dump(run_log, f)

    m = run_log.metrics
    print(f"[demo] Completed! Nominal Pass = {m.nominal_pass}")
    print(f"       Handoff Earned      : {m.handoff_earned} (t = {m.handoff_time_sec:.2f} s)")
    print(f"       Settled Goal Arrival: {m.goal_reached_settled} (Time to Goal = {m.time_to_goal_sec:.2f} s)")
    print(f"       Collisions          : {m.num_collisions} (Min True Clearance = {m.min_true_clearance_m:.3f} m)")
    print(f"       Tracking Error      : Pos RMSE = {m.tracking_pos_rmse_m:.3f} m, Vel RMSE = {m.tracking_vel_rmse_mps:.3f} m/s")
    print(f"       DeePC Control Frac  : {100.0 * m.deepc_control_fraction:.1f}%")
    print(f"       Solver Latency (ms) : p50 = {m.solver_p50_ms:.2f}, p95 = {m.solver_p95_ms:.2f}, p99 = {m.solver_p99_ms:.2f}")
    print(f"       Telemetry saved to  : {saved['npz']} and {saved['json']}")
    return run_log


def cmd_benchmark(out_dir: Path) -> None:
    print("[benchmark] Running full staged verification & benchmark suite...")
    bundle = run_full_benchmark_suite(out_dir)
    print(f"[benchmark] Completed! Results written to {out_dir / 'benchmark_results.json'} and {out_dir / 'BENCHMARK_REPORT.md'}")
    print(json.dumps(bundle["koopman_vs_linear_analysis"]["obstacle_free_tracking_pos_rmse_m"], indent=2))


def cmd_render(out_dir: Path, mp4_name: str = "warehouse_demo.mp4") -> None:
    cache_path = out_dir / "demo_run_log.pkl"
    if cache_path.exists():
        print(f"[render] Loading logged simulation telemetry from {cache_path}...")
        with cache_path.open("rb") as f:
            run_log: SimulationRunLog = pickle.load(f)
    else:
        print("[render] No cached demo telemetry found; running demo first...")
        run_log = cmd_demo(out_dir, seed=42)

    mp4_path = out_dir / mp4_name
    print(f"[render] Rendering 1080p 30fps MP4 to {mp4_path}...")
    info = render_mission_mp4(run_log, mp4_path, fps=30, target_duration_sec=50.0)
    print(f"[render] Video rendered successfully: {json.dumps(info)}")


def cmd_theory(out_dir: Path) -> None:
    print("[theory] Running formal Koopman uncertainty-tube & stability verification suite...")
    bundle = run_theory_verification_suite(out_dir)
    print(f"[theory] All formal verification checks passed = {bundle['all_passed']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m deepc_robot.cli",
        description="Koopman-Lifted DeePC 3D Warehouse Quadrotor Simulation CLI",
    )
    parser.add_argument(
        "command",
        choices=["demo", "benchmark", "render", "theory"],
        help="Execution target: 'demo', 'benchmark', 'render', or 'theory'",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results"),
        help="Output directory for telemetry, benchmark reports, and rendered MP4 (default: results)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Scenario pseudorandom seed (default: 42)",
    )
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "demo":
        cmd_demo(args.out_dir, seed=args.seed)
    elif args.command == "benchmark":
        cmd_benchmark(args.out_dir)
    elif args.command == "render":
        cmd_render(args.out_dir)
    elif args.command == "theory":
        cmd_theory(args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())


# Koopman-DeePC Autonomous 3D Warehouse Quadrotor

**End-to-end autonomous navigation of an X500-class quadrotor in an initially unmapped 3D warehouse using online 3D LiDAR mapping, Lazy Theta\* replanning, and Koopman Data-Enabled Predictive Control (DeePC).**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Solver: OSQP](https://img.shields.io/badge/QP%20Solver-OSQP-1f6feb)](https://osqp.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](./LICENSE)

---

## Autonomous Mission Animation

Starting from a blind commissioning hover inside a clear volume, the quadrotor collects bounded flight excitation data, verifies predictor readiness in shadow mode, hands over outer-loop control to **Koopman-lifted DeePC** (`25 Hz`, `~2.3 ms` median OSQP solve), discovers warehouse racks and a mezzanine barrier online via simulated `10 Hz` 32-channel 3D LiDAR, and replans dynamically around a blind corner and over the mezzanine to settle at the goal with **zero collisions**.

![Autonomous 3D Warehouse Navigation via Koopman-DeePC](assets/warehouse_demo.gif)

### Uncertainty Tube & Online Adaptation Verification

![Closed-Loop Uncertainty Tube Verification](assets/tube_verification.png)

---

## Benchmark & Fault-Injection Results

All scenarios run at `400 Hz` 6-DOF RK4 dynamics (`200 Hz` inner attitude-rate loop, `25 Hz` outer DeePC loop, `10 Hz` 3D LiDAR with `40 ms` latency and beam dropouts, `200 Hz` noisy IMU + `50 Hz` delayed Mocap fusion).

| Scenario (`Seed 42`) | Collisions | Min True Clearance | Goal Settled | Safe Stop | Time to Goal | Pos RMSE | DeePC Active | Solver `p50 / p95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal Warehouse Mission** | `0` | `0.396 m` | Yes | Yes | `33.08 s` | `0.228 m` | `100.0%` | `2.27 / 7.87 ms` |
| **Held-Out `+0.25 kg` Payload & `1.6×` Wind** | `0` | `0.346 m` | Yes | Yes | `33.20 s` | `0.177 m` | `100.0%` | `2.45 / 7.12 ms` |
| **Blocked Upper Gate (Online Replan)** | `0` | `0.258 m` | Yes | Yes | `34.08 s` | `0.206 m` | `100.0%` | `3.18 / 8.89 ms` |
| **Mid-Flight LiDAR Outage (`t = 25.36 s`)** | `0` | `0.396 m` | Safe Brake | Yes | Stopped Safely | `0.211 m` | `40.7%` | `2.45 / 7.12 ms` |
| **Injected Solver Deadline Misses** | `0` | `0.397 m` | Yes | Yes | `33.08 s` | `0.229 m` | `99.0%` | `2.02 / 6.42 ms` |

### Controller Comparison (Obstacle-Free 3D Figure-8 + Climb, Identical Commissioning Data)

| Controller | 3D Position RMSE | Velocity RMSE | Emergency Fallbacks | Median Solve Time |
| :--- | :---: | :---: | :---: | :---: |
| Outer Cascade PID | `0.3328 m` | `0.4315 m/s` | `0` | `0.00 ms` |
| Linear-History DeePC | `0.1633 m` | `0.2683 m/s` | `1` | `1.84 ms` |
| **Nonlinear Koopman-Lifted DeePC** | **`0.1781 m`** | **`0.2861 m/s`** | **`0`** | **`1.95 ms`** |

---

## Module Structure

```text
deepc-warehouse-robotics/
├── deepc_robot/
│   ├── plant.py                  # 400 Hz 6-DOF quadrotor dynamics, X-mixer, motor lag, wind/gusts
│   ├── estimator.py              # Noisy IMU + delayed Mocap strapdown estimator & LiDAR deskewing
│   ├── lidar.py                  # 10 Hz 32-channel 3D scanning LiDAR with occlusion & dropouts
│   ├── mapping_planning.py       # Probabilistic 3D log-odds grid, 3D Lazy Theta*, safe braking backup
│   ├── deepc.py                  # Commissioning excitation, Koopman-DeePC OSQP solver & readiness gate
│   ├── controllers.py            # 200 Hz inner body-rate PID + 25 Hz outer command safety limiter
│   ├── simulator.py              # Multi-rate closed-loop simulation harness & telemetry logger
│   ├── benchmarks.py             # Staged verification, paired-seed & fault-injection suite
│   ├── renderer.py               # 1080p 3D multi-view MP4 animation renderer
│   └── cli.py                    # Unified CLI (`demo`, `benchmark`, `render`)
├── tests/test_all.py             # Automated pytest suite
├── assets/                       # Warehouse animation GIF & verification plots
├── pyproject.toml
└── requirements.txt
```

---

## Quick Start

```bash
git clone https://github.com/kucukdemiral/deepc-warehouse-robotics.git
cd deepc-warehouse-robotics
pip install -e .

# 1. Run test suite
pytest -v

# 2. Run autonomous warehouse mission & save telemetry
python -m deepc_robot.cli demo

# 3. Run full multi-seed & fault-injection benchmark suite
python -m deepc_robot.cli benchmark

# 4. Render 1080p MP4 video from logged telemetry
python -m deepc_robot.cli render
```

---

## License

MIT License — see [LICENSE](./LICENSE).

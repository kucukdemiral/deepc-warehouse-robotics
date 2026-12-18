"""Automated pytest verification suite for the Koopman-DeePC 3D warehouse quadrotor."""

from __future__ import annotations
import numpy as np

from deepc_robot.benchmarks import run_obstacle_free_tracking_comparison
from deepc_robot.config import SimulationScenarioConfig
from deepc_robot.lidar import verify_lidar_occlusion_and_dropout
from deepc_robot.plant import verify_plant_properties
from deepc_robot.simulator import FaultInjectionConfig, run_warehouse_mission
from deepc_robot.theory_and_uncertainty import (
    verify_corollary1_sherman_morrison_monotonicity,
    verify_lemma1_and_prop1_tube_containment,
    verify_theorem1_aggressive_nonlinear_regime,
)
from deepc_robot.warehouse import WarehouseWorld


def test_plant_hover_mixer_and_motor_lag() -> None:
    res = verify_plant_properties()
    assert res["passed"] is True
    assert res["hover_pos_drift_m"] < 1e-9
    assert res["mixer_identity_error"] < 1e-12
    assert res["axis_signs_ok"] is True
    assert res["motor_tau_error"] < 1e-4


def test_cold_start_hover_refuses_takeover() -> None:
    cfg = SimulationScenarioConfig(seed=42)
    log = run_warehouse_mission(
        cfg,
        FaultInjectionConfig(controller_type="koopman_deepc", cold_start_hover_only=True),
        scenario_name="pytest_cold_start",
    )
    assert log.metrics.handoff_earned is False
    assert len(log.metrics.handoff_refusal_reasons) >= 2
    reasons_joined = " | ".join(log.metrics.handoff_refusal_reasons)
    assert "excitation" in reasons_joined.lower() or "insufficient" in reasons_joined.lower()


def test_lidar_wall_occlusion_and_dropout_preservation() -> None:
    res = verify_lidar_occlusion_and_dropout()
    assert res["passed"] is True
    assert res["hits_on_front_wall"] > 20
    assert res["hits_on_occluded_rear_through_wall"] == 0
    assert res["behind_wall_voxel_is_unknown"] is True
    assert res["erased_wall_voxels_by_dropouts"] == 0
    assert res["hits_on_rear_obstacle_from_corner"] > 10


def test_swept_vehicle_collision_checker() -> None:
    world = WarehouseWorld(blocked_route_variant=False)
    # Segment in clear launch zone must be collision-free with high clearance
    c_clear, col_clear, _ = world.swept_vehicle_clearance(
        np.array([0.8, 0.0, 1.15]),
        np.array([1.2, 0.2, 1.25]),
    )
    assert not col_clear
    assert c_clear > 0.8

    # Segment passing through Rack_Wall_1_BlindCorner (x in [4.35, 5.05], y=0.0, z=1.0) must collide
    c_hit, col_hit, name_hit = world.swept_vehicle_clearance(
        np.array([4.0, 0.0, 1.0]),
        np.array([5.5, 0.0, 1.0]),
    )
    assert col_hit is True
    assert c_hit <= 0.0
    assert "Rack_Wall_1" in name_hit


def test_obstacle_free_tracking_comparison() -> None:
    comp = run_obstacle_free_tracking_comparison(seed=42)
    tr = comp["tracking_results"]
    assert tr["koopman_deepc"]["pos_rmse_m"] < tr["pid"]["pos_rmse_m"]
    assert tr["linear_deepc"]["pos_rmse_m"] < tr["pid"]["pos_rmse_m"]
    assert tr["koopman_deepc"]["fallbacks"] == 0


def test_lemma1_prop1_epistemic_tube_containment() -> None:
    res = verify_lemma1_and_prop1_tube_containment(seed=42)
    assert res["passed"] is True
    assert res["ood_leverage_ratio_vs_id"] > 1.35
    assert res["in_distribution"]["prop1_stepwise_containment_rate"] >= 0.94
    assert res["out_of_distribution"]["prop1_stepwise_containment_rate"] >= 0.90


def test_corollary1_sherman_morrison_monotonic_contraction() -> None:
    res = verify_corollary1_sherman_morrison_monotonicity(seed=42)
    assert res["passed"] is True
    assert res["monotonic_contraction_verified"] is True
    assert res["sherman_morrison_frob_error"] < 1e-10
    assert res["leverage_reduction_pct"] > 10.0


def test_stage1_terminal_lqr_admissibility_and_mismatch() -> None:
    res = verify_theorem1_aggressive_nonlinear_regime(seed=42)
    assert res["passed"] is True
    lqr = res["terminal_lqr_construction"]
    assert abs(lqr["K_f_norm_2"] - 4.64410339) < 1e-6
    assert abs(lqr["closed_loop_spectral_radius"] - 0.93598810) < 1e-6
    assert abs(lqr["cf_input_admissible_Qterm"] - 3.84849423) < 1e-6
    assert abs(lqr["cf_slew_from_hover_Qterm"] - 0.38961997) < 1e-6
    assert abs(lqr["cf_slew_linear_step_Qterm"] - 6.83560542) < 1e-5
    assert abs(lqr["cf_slew_bwd_linear_step_Qterm"] - 3.09660337) < 1e-5
    assert abs(lqr["cf_certified_intersected_Qterm"] - 0.38961997) < 1e-6
    assert lqr["max_pitch_rate_on_invalid_cf_1384_Qterm_radps"] > 41.7
    assert abs(lqr["lam_max_pure_lyapunov_diff_norm_Qterm"] - 0.54025045) < 1e-6
    assert abs(lqr["lam_max_M_term_norm_Qterm"] - 3.00990297) < 1e-6
    assert abs(lqr["lam_max_M_term_hover_slew_norm_Qterm"] - 8.23444968) < 1e-6
    assert lqr["max_dare_residual_abs"] < 1e-10



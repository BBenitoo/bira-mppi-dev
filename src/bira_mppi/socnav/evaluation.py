"""Programmatic SocNavGym evaluation, independent of command-line parsing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Literal

import torch

from bira_mppi.core.mppi.cost import MPPICostConfig
from bira_mppi.core.mppi.interaction_modes import InteractionModeConfig
from bira_mppi.paths import PROJECT_ROOT
from bira_mppi.socnav import runtime
from bira_mppi.socnav.adapter import SocNavGymAdapter
from bira_mppi.socnav.planners import (
    ModeMPPICVPlanner,
    ModeMPPIVRCPlanner,
)
from bira_mppi.core.config import StructuredModeMPPIConfig
from bira_mppi.socnav.runner import PairedEvaluationResult, run_paired_socnavgym_evaluation
from bira_mppi.socnav.variants import EvaluationVariant
from bira_mppi.core.vrc.forces import RobotForceParameters

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "experiments" / "navigation" / "configs" / "socnavgym.yaml"
PLANNER_SELECTIONS = ("both", "cv", "vrc")
_PLANNER_DEFAULTS = StructuredModeMPPIConfig()


@dataclass(frozen=True)
class EvaluationRequest:
    """Inputs for one evaluation; output paths and CLI syntax belong to callers.

    Optional inference/risk JSON files retain the existing opt-in configuration
    semantics. Mode proposals reuse the typed mode configuration.
    """

    config: Path = DEFAULT_CONFIG
    planner: Literal["both", "cv", "vrc"] = "both"
    seeds: tuple[int, ...] = (0,)
    planner_seed_offset: int = 0
    execution_order_offset: int = 0
    max_steps: int | None = None
    device: Literal["auto", "cpu", "cuda"] = "auto"
    summary_only: bool = False
    record_replay: bool = False
    record_diagnostics: bool = False
    horizon: int = _PLANNER_DEFAULTS.horizon
    mode_config: InteractionModeConfig = field(default_factory=InteractionModeConfig)
    cost_config: MPPICostConfig = field(default_factory=MPPICostConfig)
    mppi_sigma: tuple[float, float] = _PLANNER_DEFAULTS.mppi_sigma
    mppi_lambda: float = _PLANNER_DEFAULTS.mppi_lambda
    prediction_chunk_size: int | None = _PLANNER_DEFAULTS.prediction_chunk_size
    extra_clearance: float = _PLANNER_DEFAULTS.extra_clearance
    responsiveness_config: Path | None = None
    risk_config: Path | None = None
    experiment_mode: str = _PLANNER_DEFAULTS.experiment_mode
    uncertainty_seed: int | None = None
    record_belief: bool = False
    stochastic_backend: Literal["eager", "compiled"] = "eager"
    robot_start: tuple[float, float] | None = None
    robot_goal: tuple[float, float] | None = None
    variants: tuple[EvaluationVariant, ...] | None = None
    execution_order_policy: Literal["alternating", "rotate"] = "alternating"
    robot_force_params: RobotForceParameters | None = None


def _planner_factories(
    selection: str,
    *,
    config: StructuredModeMPPIConfig,
    device: torch.device,
    record_belief: bool = False,
    robot_force_params: RobotForceParameters | None = None,
):
    available = {
        ModeMPPICVPlanner.name: lambda: ModeMPPICVPlanner(
            config=config,
            device=device,
            record_belief=record_belief,
        ),
        ModeMPPIVRCPlanner.name: lambda: ModeMPPIVRCPlanner(
            robot_force_params=(replace(robot_force_params) if robot_force_params is not None else None),
            config=config,
            device=device,
            record_belief=record_belief,
        ),
    }
    if selection == "both":
        return available
    selected_name = {
        "cv": ModeMPPICVPlanner.name,
        "vrc": ModeMPPIVRCPlanner.name,
    }[selection]
    return {selected_name: available[selected_name]}


def _result_document(
    result: PairedEvaluationResult,
    *,
    request: EvaluationRequest,
    planner_config: StructuredModeMPPIConfig,
    device: torch.device,
) -> dict[str, Any]:
    config_path = Path(request.config).resolve()
    document = result.to_dict(
        include_replay=request.record_replay,
        include_planner_trace=request.record_diagnostics or request.record_belief,
    )
    document["metadata"] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        **runtime.collect_runtime_metadata(device),
        "environment_config": str(config_path),
        "environment_config_sha256": runtime.file_sha256(config_path),
        "planner_config": runtime.planner_config_metadata(planner_config),
        "planner_seed_offset": request.planner_seed_offset,
        "execution_order_offset": request.execution_order_offset,
        "replay_trace": bool(request.record_replay),
        "planner_diagnostics": bool(request.record_diagnostics or request.record_belief),
        "belief_recording": bool(request.record_belief),
    }
    if request.robot_force_params is not None:
        document["metadata"]["robot_force_params"] = asdict(request.robot_force_params)
    return document


def run_evaluation(request: EvaluationRequest) -> dict[str, Any]:
    """Run one configured evaluation and return its unwritten JSON document."""
    config_path = Path(request.config).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"SocNavGym config not found: {config_path}")
    if (request.record_diagnostics or request.record_belief) and request.summary_only:
        raise ValueError("planner diagnostics require planner trace recording; remove --summary-only")
    if request.record_replay and request.summary_only:
        raise ValueError("record_replay conflicts with --summary-only")
    device = runtime.resolve_device(request.device)
    if request.variants is not None:
        return _run_variant_evaluation(request, config_path, device)
    mode_config = request.mode_config
    experiment_mode = request.experiment_mode
    if experiment_mode != "deterministic_vrc" and request.planner != "vrc":
        raise ValueError("belief experiment modes require --planner vrc")
    inference_config = None
    responsiveness_path = request.responsiveness_config
    if responsiveness_path is not None:
        if request.planner != "vrc":
            raise ValueError("responsiveness observation requires --planner vrc")
        # Leave the baseline free of belief imports, state, and inference work.
        from bira_mppi.core.belief.observer import ResponsivenessInferenceConfig
        from bira_mppi.socnav.responsiveness import ResponsivenessObserver

        parameters = json.loads(Path(responsiveness_path).expanduser().read_text())
        if not isinstance(parameters, dict):
            raise ValueError("responsiveness configuration must be a JSON object")
        inference_config = ResponsivenessInferenceConfig(**parameters)
    pedestrian_risk = None
    risk_path = request.risk_config
    if risk_path is not None:
        from bira_mppi.core.mppi.risk import PedestrianRiskConfig

        risk_parameters = json.loads(Path(risk_path).expanduser().read_text())
        if not isinstance(risk_parameters, dict):
            raise ValueError("risk configuration must be a JSON object")
        pedestrian_risk = PedestrianRiskConfig(**risk_parameters)
    planner_config = StructuredModeMPPIConfig(
        horizon=request.horizon,
        pedestrian_risk=pedestrian_risk,
        experiment_mode=experiment_mode,
        responsiveness_inference=(inference_config if experiment_mode != "deterministic_vrc" else None),
        uncertainty_seed=request.uncertainty_seed,
        stochastic_backend=request.stochastic_backend,
        mppi_sigma=tuple(request.mppi_sigma),
        mppi_lambda=request.mppi_lambda,
        mode_config=mode_config, cost_config=request.cost_config,
        prediction_chunk_size=request.prediction_chunk_size,
        extra_clearance=request.extra_clearance,
    )
    responsiveness_observer_factory = None
    if inference_config is not None and experiment_mode == "deterministic_vrc":
        # Preserve observation-only inference as an independently runnable ablation.
        responsiveness_observer_factory = lambda: ResponsivenessObserver(inference_config)

    factories = _planner_factories(
        request.planner,
        config=planner_config,
        device=device,
        record_belief=request.record_belief,
        robot_force_params=request.robot_force_params,
    )
    robot_start = request.robot_start
    robot_goal = request.robot_goal
    if (robot_start is None) != (robot_goal is None):
        raise ValueError("robot_start and robot_goal must be specified together")
    paired_result = run_paired_socnavgym_evaluation(
        lambda: SocNavGymAdapter(
            config_path,
            fixed_robot_start=robot_start,
            fixed_robot_goal=robot_goal,
        ),
        factories,
        env_seeds=request.seeds,
        planner_seed_for_env=lambda env_seed: env_seed + request.planner_seed_offset,
        max_steps=request.max_steps,
        execution_order_offset=request.execution_order_offset,
        execution_order_policy=request.execution_order_policy,
        responsiveness_observer_factory=responsiveness_observer_factory,
        record_diagnostics=request.record_diagnostics or request.record_belief,
    )
    return _result_document(
        paired_result,
        request=request,
        planner_config=planner_config,
        device=device,
    )


def _run_variant_evaluation(request: EvaluationRequest, config_path: Path, device: torch.device) -> dict[str, Any]:
    """Run declared variants through the same planner constructors and paired runner."""
    variants = request.variants
    if not variants or len({v.id for v in variants}) != len(variants):
        raise ValueError("evaluation variants must have distinct nonempty IDs")
    if (request.responsiveness_config is not None or request.risk_config is not None
        or request.experiment_mode != "deterministic_vrc" or request.uncertainty_seed is not None
        or request.planner != "both" or request.stochastic_backend != "eager"):
        raise ValueError("variant definitions cannot be combined with single-planner overrides")
    if (request.robot_start is None) != (request.robot_goal is None):
        raise ValueError("robot_start and robot_goal must be specified together")
    shared = StructuredModeMPPIConfig(
        horizon=request.horizon, mode_config=request.mode_config, cost_config=request.cost_config,
        mppi_sigma=tuple(request.mppi_sigma), mppi_lambda=request.mppi_lambda,
        prediction_chunk_size=request.prediction_chunk_size, extra_clearance=request.extra_clearance,
    )
    configs = {v.id: v.planner_config(shared) for v in variants}
    factories = {}
    observer_factories = {}
    for variant in variants:
        selection = "cv" if variant.predictor == "constant_velocity" else "vrc"
        # Only online variants own a belief whose evidence can be recorded.
        base_factory = next(iter(_planner_factories(
            selection, config=configs[variant.id], device=device,
            robot_force_params=request.robot_force_params,
            record_belief=(request.record_belief and variant.inference_application == "online"),
        ).values()))

        def make_planner(factory=base_factory, variant_id=variant.id):
            planner = factory()
            planner.name = variant_id  # identity only; predictor/algorithm remain unchanged
            return planner

        factories[variant.id] = make_planner
        if variant.inference_application == "observation_only":
            from bira_mppi.socnav.responsiveness import ResponsivenessObserver
            observer_factories[variant.id] = lambda config=variant.inference_config: ResponsivenessObserver(config)
    result = run_paired_socnavgym_evaluation(
        lambda: SocNavGymAdapter(config_path, fixed_robot_start=request.robot_start,
                                fixed_robot_goal=request.robot_goal),
        factories, env_seeds=request.seeds,
        planner_seed_for_env=lambda seed: seed + request.planner_seed_offset,
        max_steps=request.max_steps, execution_order_offset=request.execution_order_offset,
        execution_order_policy=request.execution_order_policy,
        responsiveness_observer_factories=observer_factories,
        record_diagnostics=request.record_diagnostics or request.record_belief,
    )
    document = _result_document(result, request=request, planner_config=shared, device=device)
    metadata = document["metadata"]
    del metadata["planner_config"]
    metadata["variants"] = [v.to_dict() for v in variants]
    metadata["variant_configs"] = json.loads(json.dumps({
        v.id: runtime.planner_config_metadata(configs[v.id]) for v in variants
    }))
    if request.robot_force_params is not None:
        for variant in variants:
            if variant.predictor == "vrc":
                metadata["variant_configs"][variant.id]["robot_force_params"] = asdict(request.robot_force_params)
    metadata["execution_order_policy"] = request.execution_order_policy
    return document

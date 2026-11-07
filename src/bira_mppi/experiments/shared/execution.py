"""Construct explicit planner inputs for paired SocNavGym experiments."""
from pathlib import Path
import json
from .artifacts import json_bytes


def model_metadata(config):
    """Resolve typed model metadata from explicit inputs, without simulation."""
    from dataclasses import asdict
    from bira_mppi.socnav import runtime
    from bira_mppi.core.config import StructuredModeMPPIConfig
    request = evaluation_request(config, Path("environment.json"), config["environment_seeds"][0], 0)
    shared = StructuredModeMPPIConfig(horizon=request.horizon, mode_config=request.mode_config,
        cost_config=request.cost_config, mppi_sigma=request.mppi_sigma, mppi_lambda=request.mppi_lambda,
        prediction_chunk_size=request.prediction_chunk_size, extra_clearance=request.extra_clearance)
    result = {}
    for variant in request.variants:
        actual = runtime.planner_config_metadata(variant.planner_config(shared))
        if variant.predictor == "vrc":
            actual["robot_force_params"] = asdict(request.robot_force_params)
        result[variant.id] = actual
    return json.loads(json_bytes(result))


def evaluation_request(config, environment_path, seed, index, *, record=False, namespace="bira_mppi"):
    """Construct all inputs explicitly from saved values, preserving RNG policy."""
    from importlib import import_module
    algorithm_namespace = namespace + ".core" if namespace == "bira_mppi" else namespace
    EvaluationRequest = import_module(namespace + ".socnav.evaluation").EvaluationRequest
    EvaluationVariant = import_module(namespace + ".socnav.variants").EvaluationVariant
    MPPICostConfig = import_module(algorithm_namespace + ".mppi.cost").MPPICostConfig
    InteractionModeConfig = import_module(algorithm_namespace + ".mppi.interaction_modes").InteractionModeConfig
    RobotForceParameters = import_module(algorithm_namespace + ".vrc.forces").RobotForceParameters
    p, e = config["planner"], config["environment"]
    mode = {**p["mode_parameters"], "mode_sample_counts": p["samples_per_mode"]}
    # Legacy source archives still accept their original recording metadata.
    legacy_options = {}
    if namespace != "bira_mppi":
        legacy_options["visualization_samples_per_mode"] = config["variant_configs"][config["variants"][0]["id"]]["visualization_samples_per_mode"]
    return EvaluationRequest(
        config=Path(environment_path), seeds=(seed,), device=config["device"],
        planner_seed_offset=config["planner_seed_offset"], execution_order_policy="rotate",
        execution_order_offset=index % len(config["variants"]), max_steps=None,
        summary_only=not record, record_replay=record, variants=tuple(EvaluationVariant.from_dict(v) for v in config["variants"]),
        horizon=p["horizon"], robot_start=tuple(e["robot_start"]), robot_goal=tuple(e["robot_goal"]),
        cost_config=MPPICostConfig(**p["cost_config"]), mode_config=InteractionModeConfig(**mode),
        mppi_sigma=tuple(p["mppi_sigma"]), mppi_lambda=p["mppi_lambda"],
        prediction_chunk_size=p["prediction_chunk_size"], extra_clearance=p["extra_clearance"],
        robot_force_params=RobotForceParameters(**config["robot_force_params"]), **legacy_options)

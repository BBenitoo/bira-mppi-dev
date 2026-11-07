"""Paired closed-loop BIRA-MPPI belief separation under three ORCA conditions.

Only experiment orchestration and observation export live here. The production
planner, causal observer, ORCA execution and episode termination are reused.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import csv
import json
from pathlib import Path
import tarfile
import time

from bira_mppi.paths import PROJECT_ROOT
from bira_mppi.socnav import runtime
from bira_mppi.socnav.planners import ModeMPPIVRCPlanner
from bira_mppi.socnav.runner import run_socnavgym_episode
from bira_mppi.core.vrc.forces import RobotForceParameters
from ..navigation.config import paper_navigation_config, protocols
from ..shared.config import algorithm_metadata
from ..shared.artifacts import (
    ExperimentError, collect_provenance, read_json, source_files,
    verify_belief_snapshot, write_json as _write_json,
)
from .analysis import aggregate_run
from .data import (
    VARIANT_ID, PROBABILITIES, extract_belief_episode, encounter_diagnostics,
    _verify_pair, _validate_saved_episode,
)


PROTOCOL = protocols()["figure4"]["output_family"]
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/socnavgym" / PROTOCOL


def paper_belief_config():
    """Reconstruct the original setup from its source and recovered suite.

    This resolves an execution path; it does not claim recovered Fig. 4 data.
    """
    from .scene import scenario_for_seed
    navigation = paper_navigation_config("table1")["conditions"]["avoid00"]
    definition = protocols()["figure4"]
    seeds = list(range(definition["seed_start"], definition["seed_start"] + definition["seed_count"]))
    environment = deepcopy(navigation["resolved_environment"])
    environment["env"].update(min_dynamic_humans=3, max_dynamic_humans=3)
    environment["human"]["prob_to_avoid_robot"] = 1.0
    planner = deepcopy(navigation["variant_configs"][VARIANT_ID])
    planner.pop("robot_force_params")
    return {"schema_version": 1, "protocol": PROTOCOL, "environment_seeds": seeds,
        "probabilities": list(PROBABILITIES), "expected_episodes": 3 * len(seeds), "formal_scale": True, "record_belief": True,
        "device": navigation["device"], "max_steps": None, "planner_seed_offset": navigation["planner_seed_offset"],
        "condition_order": "seeds outermost, rotate probabilities by seed index",
        "variant": deepcopy(navigation["variants"][-1]), "planner_config": planner,
        "robot_force_params": deepcopy(navigation["robot_force_params"]), "environment": environment,
        "scenario_by_seed": {str(seed): scenario_for_seed(seed) for seed in seeds},
        **{k: definition[k] for k in ("checkpoints", "primary_checkpoint", "bootstrap_seed", "bootstrap_samples")},
        "configuration_provenance": {"status": definition["configuration_status"],
            "navigation_source": navigation["source"], "scene": "bira_mppi.experiments.belief.scene.scenario_for_seed"}}


def resolve_protocol(*, config_path=None, seeds=None, device=None, max_steps=None):
    """Recover all simulator/planner parameters from the original Fig. 4 config."""
    from bira_mppi.socnav.variants import EvaluationVariant
    from bira_mppi.core.config import StructuredModeMPPIConfig
    from bira_mppi.core.mppi.cost import MPPICostConfig
    from bira_mppi.core.mppi.interaction_modes import InteractionModeConfig
    from .scene import scenario_for_seed
    config = deepcopy(read_json(config_path)) if config_path is not None else paper_belief_config()
    if config["protocol"] != PROTOCOL:
        raise ExperimentError("Expected the three-pedestrian Fig. 4 protocol")
    environment = config["environment"]
    if any(environment["env"][k] != 3 for k in ("min_dynamic_humans", "max_dynamic_humans")):
        raise ExperimentError("Fig. 4 requires the separate three-pedestrian scene")
    p = config["planner_config"]
    mode = {**p["mode_parameters"], "mode_sample_counts": p["samples_per_mode"]}
    shared = StructuredModeMPPIConfig(horizon=p["horizon"], cost_config=MPPICostConfig(**p["cost_config"]),
        mode_config=InteractionModeConfig(**mode), mppi_sigma=tuple(p["mppi_sigma"]),
        mppi_lambda=p["mppi_lambda"], prediction_chunk_size=p["prediction_chunk_size"], extra_clearance=p["extra_clearance"])
    variant = EvaluationVariant.from_dict(config["variant"])
    planner = variant.planner_config(shared)
    force = RobotForceParameters(**config["robot_force_params"])
    if (variant.id != VARIANT_ID or variant.inference_config.update_method != "linear_gaussian"
            or variant.experiment_mode != "belief_mean_cvar" or (force.strength, force.maximum_force) != (1.5, 2.5)
            or (variant.risk_config.S, variant.risk_config.alpha, variant.risk_config.beta) != (16, .8, .4)):
        raise ExperimentError("Original Fig. 4 inference/risk/force semantics differ")
    if json.loads(json.dumps(runtime.planner_config_metadata(planner))) != algorithm_metadata(p):
        raise ExperimentError("Recovered per-model parameters do not resolve to the saved configuration")
    original = deepcopy(config)
    config["planner_config"] = algorithm_metadata(p)
    config["record_belief"] = True
    if seeds is not None:
        config["environment_seeds"] = list(seeds)
        config["scenario_by_seed"] = {str(s): scenario_for_seed(s) for s in seeds}
    seeds = config["environment_seeds"]
    if (not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)):
        raise ExperimentError("Seeds must be distinct uint32 integers")
    if config["probabilities"] != list(PROBABILITIES):
        raise ExperimentError("Fig. 4 requires three paired response conditions")
    if any(config["scenario_by_seed"][str(seed)] != scenario_for_seed(seed) for seed in seeds):
        raise ExperimentError("Saved encounter geometry differs from the seeded scene")
    if max_steps is not None and (type(max_steps) is not int or not 0 < max_steps < environment["episode"]["episode_length"]):
        raise ExperimentError("--max-steps must shorten the episode; omit for full termination")
    if device is not None:
        config["device"] = device
    config["max_steps"] = max_steps if max_steps is not None else config["max_steps"]
    config["expected_episodes"] = 3 * len(seeds)
    config["formal_scale"] = len(seeds) == 50 and config["max_steps"] is None
    config["input_provenance"] = original
    config.update(collect_provenance(config["device"]))
    return config, planner, force


def _save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_belief_separation(output_dir=DEFAULT_OUTPUT, *, seeds=None,
                          device=None, max_steps=None, plots=True, config_path=None):
    """Save each episode atomically, resume only unchanged source/config/runtime."""
    from bira_mppi.experiments.belief.scene import StaggeredEncounterAdapter

    config, planner_config, force = resolve_protocol(config_path=config_path, seeds=seeds, device=device, max_steps=max_steps)
    output = Path(output_dir).expanduser().resolve()
    config_path = output / "run_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("source/config/runtime changed; select a new output directory")
    else:
        if output.exists() and {p.name for p in output.iterdir()} - {".run.lock"}:
            raise FileExistsError("output directory has artifacts without run_config.json")
        output.mkdir(parents=True, exist_ok=True)
        _write_json(config_path, config)
        with tarfile.open(output / "source_snapshot.tar.gz", "x:gz") as archive:
            for name, path in source_files().items():
                archive.add(path, arcname=name, recursive=False)
    verify_belief_snapshot(output, config)
    completed = 0
    for index, seed in enumerate(config["environment_seeds"]):
        if collect_provenance(config["device"]) != {"source": config["source"], "runtime": config["runtime"]}:
            raise ExperimentError("Source/runtime changed during experiment")
        reference = None
        offset = index % len(PROBABILITIES)
        for probability in PROBABILITIES[offset:] + PROBABILITIES[:offset]:
            if collect_provenance(config["device"]) != {"source": config["source"], "runtime": config["runtime"]}:
                raise ExperimentError("Source/runtime changed during experiment")
            condition_dir = output / {0.0: "avoid00", 0.5: "avoid05", 1.0: "avoid10"}[probability]
            directory = condition_dir / f"seed-{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            env_path = condition_dir / "environment.json"
            environment = deepcopy(config["environment"])
            environment["human"]["prob_to_avoid_robot"] = probability
            if not env_path.exists():
                _write_json(env_path, environment)
            elif json.loads(env_path.read_text()) != environment:
                raise ValueError("saved environment was modified")
            episode_path = directory / "evaluation.json"
            try:
                if episode_path.exists():
                    saved = json.loads(episode_path.read_text())
                    _validate_saved_episode(saved, config, seed, probability)
                    episode = saved["episode"]
                else:
                    print(f"running seed={seed} pp={probability:g} ({completed+1}/{config['expected_episodes']})", flush=True)
                    planner = ModeMPPIVRCPlanner(
                        config=planner_config, device=runtime.resolve_device(config["device"]),
                        robot_force_params=replace(force), record_belief=True,
                    )
                    planner.name = VARIANT_ID
                    started = time.perf_counter()
                    with StaggeredEncounterAdapter(env_path) as adapter:
                        result = run_socnavgym_episode(
                            adapter, planner, env_seed=seed,
                            planner_seed=seed + config["planner_seed_offset"],
                            max_steps=config["max_steps"], record_diagnostics=True,
                        )
                    episode = result.to_dict(include_replay=True, include_planner_trace=True)
                    saved = {
                        "prob_to_avoid_robot": probability, "episode": episode,
                        "elapsed_seconds": time.perf_counter() - started,
                        "runner_limit_reached": result.runner_limit_reached,
                    }
                    _write_json(episode_path, saved, exclusive=True)
                belief = extract_belief_episode(episode, probability=probability)
                belief["summary"]["runner_limit_reached"] = saved["runner_limit_reached"]
                belief["encounter_diagnostics"] = encounter_diagnostics(episode, belief)
                if reference is not None:
                    _verify_pair(reference, belief)
                else:
                    reference = belief
                belief_path = directory / "belief.json"
                if belief_path.exists():
                    if read_json(belief_path) != belief:
                        raise ExperimentError("Saved belief differs from recorded evaluation")
                else:
                    _write_json(belief_path, belief, exclusive=True)
                _save_rows(directory / "belief_steps.csv", belief["rows"])
                completed += 1
                _write_json(output / "progress.json", {"status": "running", "completed_episodes": completed,
                            "expected_episodes": config["expected_episodes"], "last_seed": seed,
                            "last_probability": probability}, exclusive=False)
                print(f"saved seed={seed} pp={probability:g}, steps={episode['summary']['steps']}", flush=True)
            except BaseException as error:
                _write_json(output / "progress.json", {"status": "failed", "completed_episodes": completed,
                            "expected_episodes": config["expected_episodes"], "seed": seed,
                            "probability": probability, "error": f"{type(error).__name__}: {error}"}, exclusive=False)
                raise
    summary = aggregate_run(output, plots=plots)
    _write_json(output / "progress.json", {"status": "complete", "completed_episodes": completed,
                "expected_episodes": config["expected_episodes"]}, exclusive=False)
    return summary

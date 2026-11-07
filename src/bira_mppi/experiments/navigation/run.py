"""Navigation execution and command-line helpers shared by experiment entries."""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
from pathlib import Path
from bira_mppi.paths import PROJECT_ROOT
from ..shared.artifacts import ExperimentError, collect_provenance, digest, json_bytes, read_json, run_lock, sha256, snapshot, write_json
from ..shared.config import algorithm_metadata, conditions
from ..shared.execution import evaluation_request, model_metadata
from . import config as navigation_config
from .analysis import aggregate, shard_identity, validate_document
from .config import require_resolved


def run(config, output_root, *, original_config=None):
    """Full episodes, rotating matched seeds, validated resume and exclusive shards."""
    from bira_mppi.socnav import evaluation
    require_resolved(config)
    root = Path(output_root).expanduser().resolve()
    config = json.loads(json_bytes(config))
    original_config = json.loads(json_bytes(original_config if original_config is not None else config))
    initial_provenance = {}
    for name, c in conditions(config).items():
        initial_provenance[name] = collect_provenance(c["device"])
        original = conditions(original_config)[name]
        c["input_provenance"] = {"resolved_config": deepcopy(original), "resolved_config_sha256": digest(original)}
        c["variant_configs"] = {key: algorithm_metadata(value) for key, value in c["variant_configs"].items()}
        c.update(initial_provenance[name])
        # Refuse stale per-model settings before any output is written.
        if model_metadata(c) != c["variant_configs"]:
            raise ExperimentError("Resolved model settings differ; check the explicit configuration")
    with run_lock(root):
        path = root / "run_config.json"
        if path.exists():
            if read_json(path) != config:
                raise ExperimentError("Configuration, source or runtime changed; choose a new output root")
        else:
            if {p.name for p in root.iterdir()} - {".run.lock"}:
                raise ExperimentError("Artifacts without a run config; choose an empty output root")
            write_json(path, config, exclusive=True)
        for name, c in conditions(config).items():
            directory = root / name
            directory.mkdir(parents=True, exist_ok=True)
            if name != "." and not (directory / "run_config.json").exists():
                write_json(directory / "run_config.json", c, exclusive=True)
            if not (directory / "environment.json").exists():
                write_json(directory / "environment.json", c["resolved_environment"], exclusive=True)
            snapshot(directory, c)
        aggregate(root, write=False)  # Validate every existing shard before resuming.
        names = list(conditions(config))
        seed_lists = [c["environment_seeds"] for c in conditions(config).values()]
        if any(s != seed_lists[0] for s in seed_lists):
            raise ExperimentError("Conditions must use the same ordered seeds")
        for index, seed in enumerate(seed_lists[0]):
            offset = index % len(names)
            for name in names[offset:] + names[:offset]:
                c = conditions(config)[name]
                if collect_provenance(c["device"]) != initial_provenance[name]:
                    raise ExperimentError("Source/runtime changed during the run")
                directory = root / name
                target = directory / "shards" / f"seeds-{seed}.json"
                if target.exists():
                    continue
                if sha256(directory / "environment.json") != c["environment"]["config_sha256"]:
                    raise ExperimentError("Environment changed during the run")
                document = evaluation.run_evaluation(evaluation_request(c, directory / "environment.json", seed, index))
                document["paper"] = shard_identity(c, index)
                validate_document(document, c, index)
                if collect_provenance(c["device"]) != initial_provenance[name]:
                    raise ExperimentError("Source/runtime changed during evaluation")
                write_json(target, document, exclusive=True)
        return aggregate(root)


def apply_overrides(config, args):
    config = deepcopy(config)
    for c in conditions(config).values():
        if args.device:
            c["device"] = args.device
        for arg, key in ((args.force_strength, "strength"), (args.maximum_force, "maximum_force")):
            if arg is not None:
                c["robot_force_params"][key] = arg
        for v in c["variants"]:
            if v["predictor"] == "vrc":
                c["variant_configs"][v["id"]]["robot_force_params"] = deepcopy(c["robot_force_params"])
    return config


def build_parser(description, *, table="table1"):
    parser = argparse.ArgumentParser(description=description)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("run", "aggregate"):
        action.add_argument("--" + name, action="store_true")
    parser.add_argument("--config", type=Path, help="complete run_config.json (or explicitly edited copy)")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs/socnavgym" / navigation_config.protocols()[table]["output_family"])
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--force-strength", type=float)
    parser.add_argument("--maximum-force", type=float)
    parser.add_argument("--custom", action="store_true", help="explicitly run an edited resolved config as a custom experiment")
    return parser


def execute(args, *, table="table1", validator=None):
    overrides = args.custom or args.device is not None or args.force_strength is not None or args.maximum_force is not None
    if any(value is not None and (not 0 < value < float("inf"))
           for value in (args.force_strength, args.maximum_force)):
        raise ExperimentError("Force overrides must be finite and positive")
    if args.aggregate:
        if overrides or args.config is not None:
            raise ExperimentError("Aggregation uses the saved output config; overrides apply to new runs")
        return aggregate(args.output_root)
    config = navigation_config.load_config(args.config) if args.config is not None else navigation_config.paper_navigation_config(table)
    original_config = deepcopy(config)
    if validator is not None and not args.custom:
        validator(config)
    config = apply_overrides(config, args)
    if overrides:
        for c in conditions(config).values():
            c["release_context"] = {"custom_experiment": True, "paper_equivalence_claimed": False}
    return run(config, args.output_root, original_config=original_config)

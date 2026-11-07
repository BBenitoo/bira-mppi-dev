"""Navigation presets and full-episode experiment validation."""
from copy import deepcopy
import hashlib
from pathlib import Path
from ..shared.artifacts import ExperimentError, digest, json_bytes, read_json, sha256
from ..shared.config import conditions, load_preset
from ..shared.execution import model_metadata

CONFIG_ROOT = Path(__file__).with_name("configs")
ENVIRONMENT_CONFIG = CONFIG_ROOT / "socnavgym.yaml"


def protocols():
    """Assemble the paper catalog from independently editable experiment files."""
    return {
        "table1": load_preset(CONFIG_ROOT / "paper_comparison.json"),
        "table2": load_preset(CONFIG_ROOT / "risk_ablation.json"),
        "figure3": load_preset(CONFIG_ROOT / "decision_recording.json"),
        "figure4": load_preset(CONFIG_ROOT.parent.parent / "belief/configs/paper_evolution.json"),
        "navigation_parameters": load_preset(CONFIG_ROOT / "parameters.json"),
    }


def paper_navigation_config(table):
    """Explicit recovered paper settings; no pilot preset or mutable suite."""
    import yaml
    definition = protocols()
    paper, shared = definition[table], definition["navigation_parameters"]
    asset = CONFIG_ROOT / shared["environment_asset"]
    if sha256(asset) != shared["environment_sha256"]:
        raise ExperimentError("Packaged simulator asset differs from recovered original")
    base_environment = yaml.safe_load(asset.read_text())
    selected = [deepcopy(shared["variants"][name]) for name in paper["planners"]]
    seeds = list(range(paper["seed_start"], paper["seed_start"] + paper["seed_count"]))
    planner = deepcopy(shared["planner"])
    planner["robot_candidate_count"] = sum(planner["samples_per_mode"].values())
    planner["refined_mode_count"] = len(planner["mode_names"])
    cases = paper["conditions"] if table == "table1" else {".": paper["condition"]}
    configs = {}
    for name, probability in cases.items():
        environment = deepcopy(base_environment)
        environment["human"]["prob_to_avoid_robot"] = probability
        config = {"schema_version": 1, "protocol": paper["output_family"] + ("/" + name if name != "." else ""),
            "environment_seeds": seeds, "expected_episodes": len(seeds) * len(selected),
            "variants": deepcopy(selected), "planner": deepcopy(planner), "planner_seed_offset": shared["planner_seed_offset"],
            "execution_order_policy": "rotate", "max_steps": None, "summary_only": True,
            "device": shared["default_device"], "robot_force_params": deepcopy(paper["robot_force_params"]),
            "resolved_environment": environment,
            "environment": {"human_policy": "orca", "dynamic_humans": 10, "static_humans": 0,
                "prob_to_avoid_robot": probability, "time_step": shared["time_step"], "episode_length": shared["episode_length"],
                "robot_start": shared["robot_start"], "robot_goal": shared["robot_goal"], "map_size_metres": shared["map_size_metres"],
                "config_sha256": hashlib.sha256(json_bytes(environment)).hexdigest()},
            "source": {"paper_artifact_provenance": paper["provenance"],
                       "simulator_sources": shared["simulator"], "protocol_sha256": digest(definition)},
            "variant_configs": {}}
        config["variant_configs"] = model_metadata(config)
        configs[name] = config
    if table == "table2":
        return require_resolved(configs["."])
    return require_resolved({"schema_version": 1, "protocol": paper["output_family"],
        "expected_episodes": sum(c["expected_episodes"] for c in configs.values()),
        "environment_seeds": seeds, "conditions": configs})


def require_resolved(config):
    required = {"protocol", "environment_seeds", "expected_episodes", "variants", "variant_configs",
                "planner", "planner_seed_offset", "execution_order_policy", "max_steps", "summary_only",
                "device", "environment", "resolved_environment", "robot_force_params"}
    for name, c in conditions(config).items():
        if name != "." and (Path(name).name != name or name in ("..", "")):
            raise ExperimentError("Unsafe condition name")
        missing = required - c.keys()
        if missing:
            raise ExperimentError(f"{name}: recover a complete original run_config.json; missing {sorted(missing)}")
        if c.get("schema_version") != 1:
            raise ExperimentError("Unsupported saved experiment schema")
        seeds = c["environment_seeds"]
        if (not seeds or len(set(seeds)) != len(seeds)
                or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)):
            raise ExperimentError("Seeds must be distinct uint32 integers")
        names = [v["id"] for v in c["variants"]]
        if (not names or len(set(names)) != len(names) or set(names) != set(c["variant_configs"])
                or c["expected_episodes"] != len(seeds) * len(names)
                or c["execution_order_policy"] != "rotate" or c["max_steps"] is not None
                or c["summary_only"] is not True):
            raise ExperimentError("Invalid full-episode matched-seed contract")
        env = c["resolved_environment"]
        if hashlib.sha256(json_bytes(env)).hexdigest() != c["environment"]["config_sha256"]:
            raise ExperimentError("Resolved simulator configuration hash differs")
        p = c["planner"]
        required_planner = {"horizon", "mode_names", "samples_per_mode", "mode_parameters", "cost_config",
                            "robot_candidate_count", "refined_mode_count", "mppi_sigma", "mppi_lambda",
                            "prediction_chunk_size", "extra_clearance"}
        if required_planner - p.keys():
            raise ExperimentError(f"Incomplete planner: {sorted(required_planner - p.keys())}")
        if (sum(p["samples_per_mode"].values()) != p["robot_candidate_count"]
                or set(p["samples_per_mode"]) != set(p["mode_names"])
                or len(p["mode_names"]) != p["refined_mode_count"]):
            raise ExperimentError("Candidate and refinement budgets disagree")
    return config


def load_config(path):
    if path is None:
        raise ExperimentError("Original resolved configuration is unavailable. Supply --config PATH/run_config.json; see docs/paper_reproduction.md.")
    return require_resolved(read_json(path))


def validate_paper_config(config):
    require_resolved(config)
    definition = protocols()
    paper, parameters = definition["table1"], definition["navigation_parameters"]
    if set(conditions(config)) != set(paper["conditions"]):
        raise ExperimentError("Table I requires avoid00, avoid05 and avoid10")
    reference = None
    for name, c in conditions(config).items():
        e, env, p = c["environment"], c["resolved_environment"], c["planner"]
        if (any(p[k] != value for k, value in parameters["planner"].items())
                or c["variants"] != [parameters["variants"][name] for name in paper["planners"]]
                or c["planner_seed_offset"] != parameters["planner_seed_offset"]
                or e["episode_length"] != parameters["episode_length"]):
            raise ExperimentError("Table I planner, variants or seed policy differ; use --custom for edited protocols")
        if (c["environment_seeds"] != list(range(paper["seed_start"], paper["seed_start"] + paper["seed_count"]))
                or [v["id"] for v in c["variants"]] != paper["planners"]
                or (e["human_policy"], e["dynamic_humans"], e["static_humans"], e["prob_to_avoid_robot"])
                   != ("orca", 10, 0, paper["conditions"][name])
                or env["human"]["human_policy"] != "orca"
                or env["human"]["prob_to_avoid_robot"] != e["prob_to_avoid_robot"]
                or any(env["env"][k] != 10 for k in ("min_dynamic_humans", "max_dynamic_humans"))
                or any(e[k] != paper[k] for k in ("map_size_metres", "robot_start", "robot_goal", "time_step"))
                or any(p[k] != paper[k] for k in ("horizon", "samples_per_mode", "mppi_lambda", "mppi_sigma"))
                or c["robot_force_params"] != paper["robot_force_params"]
                or p["cost_config"]["collision_temporal_decay"] != paper["collision_temporal_decay"]):
            raise ExperimentError(f"{name}: settings differ from documented Table I protocol")
        expected_environment = {
            ("episode", "time_step"): .1, ("episode", "episode_length"): e["episode_length"],
            ("episode", "end_with_collision"): True, ("robot", "robot_type"): "diff-drive",
            ("env", "min_static_humans"): 0, ("env", "max_static_humans"): 0,
            ("env", "min_map_x"): 12, ("env", "max_map_x"): 12,
            ("env", "min_map_y"): 12, ("env", "max_map_y"): 12,
            ("env", "set_shape"): "no-walls", ("env", "add_corridors"): False}
        if any(env.get(section, {}).get(key) != value for (section, key), value in expected_environment.items()):
            raise ExperimentError("Table I simulator contents differ from the saved protocol metadata")
        variants = c["variants"]
        if (variants[0]["predictor"] != "constant_velocity" or variants[0]["inference"] is not None
                or variants[1]["predictor"] != "vrc" or variants[1]["inference"] is not None
                or any(v["experiment_mode"] != "deterministic_vrc" for v in variants[:2])
                or variants[2]["experiment_mode"] != "belief_mean_cvar"
                or variants[2]["risk"] != paper["risk"]):
            raise ExperimentError("Table I baseline/inference/risk semantics differ")
        inference = variants[2]["inference"]
        if (inference["method"] != paper["belief"]["method"] or inference["application"] != "online"
                or any(inference["config"][k] != value for k, value in paper["belief"].items() if k != "method")):
            raise ExperimentError("Table I belief initialization differs")
        # Additional saved metadata must also agree across response conditions.
        shared = {"planner": p, "variants": variants, "force": c["robot_force_params"],
                  "offset": c["planner_seed_offset"], "device": c["device"],
                  "resolved_environment": deepcopy(env), "environment": deepcopy(e)}
        shared["resolved_environment"]["human"].pop("prob_to_avoid_robot")
        shared["environment"].pop("prob_to_avoid_robot")
        shared["environment"].pop("config_sha256")
        if reference is not None and shared != reference:
            raise ExperimentError("Conditions differ in shared planner settings")
        reference = shared
    return config


def validate_variants(config, *, allow_extra=False):
    require_resolved(config)
    if len(conditions(config)) != 1:
        raise ExperimentError("Table II must identify one resolved response condition")
    c = next(iter(conditions(config).values()))
    expected = protocols()["table2"]["planners"]
    variants = c["variants"]
    if allow_extra:
        by_id = {v["id"]: v for v in variants}
        variants = [by_id[name] for name in expected if name in by_id]
    if [v["id"] for v in variants] != expected:
        raise ExperimentError("Expected all three risk variants, in mean/cvar/mean_cvar order")
    reference = None
    for v, mode in zip(variants, ("mean", "cvar", "mean_cvar")):
        if (v["predictor"] != "vrc" or v["experiment_mode"] != "belief_" + mode
                or v["risk"]["risk_mode"] != mode or v["inference"]["application"] != "online"):
            raise ExperimentError("Risk ablation semantics differ")
        shared = {k: value for k, value in v.items() if k not in ("id", "experiment_mode", "risk")}
        # beta is unused in mean-only and CVaR-only evaluation. Original saved
        # configs use beta=0 for both and .4 for the full method; preserve them.
        shared["risk"] = {k: value for k, value in v["risk"].items() if k not in ("risk_mode", "beta")}
        if reference is not None and shared != reference:
            raise ExperimentError("Ablation differs beyond risk aggregation")
        reference = shared
    return config

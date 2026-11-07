"""Validate saved navigation records and aggregate metrics without simulation."""
import csv
import io
import math
from pathlib import Path
from ..shared.artifacts import ExperimentError, digest, json_bytes, read_json, sha256, verify_snapshot, write_json
from ..shared.config import conditions
from ..shared.metrics import aggregate_metrics
from .config import load_config


def shard_identity(config, index):
    return {"protocol": config["protocol"], "run_config_sha256": digest(config),
            "seed_index": index, "env_seed": config["environment_seeds"][index]}


def validate_document(document, config, index):
    """Preserve the old pilot's identity, runtime, budget and pairing checks."""
    seed = config["environment_seeds"][index]
    names = [v["id"] for v in config["variants"]]
    offset = index % len(names)
    if (document.get("schema_version") != 1 or document.get("environment_seeds") != [seed]
            or document.get("planners") != names
            or document.get("execution_orders") != [names[offset:] + names[:offset]]
            or document.get("paper", document.get("pilot")) != shard_identity(config, index)):
        raise ExperimentError("Shard identity, execution order or configuration hash differs")
    metadata = document.get("metadata", {})
    expected = {**config["runtime"], "variants": config["variants"], "variant_configs": config["variant_configs"],
                "robot_force_params": config["robot_force_params"], "planner_seed_offset": config["planner_seed_offset"],
                "execution_order_offset": offset, "execution_order_policy": "rotate",
                "environment_config_sha256": config["environment"]["config_sha256"]}
    if any(metadata.get(k) != v for k, v in expected.items()):
        raise ExperimentError("Shard runtime or resolved model parameters differ")
    episodes, summaries = document.get("episodes", []), document.get("summaries", [])
    if len(episodes) != len(names) or len(summaries) != len(names):
        raise ExperimentError("Shard must contain every paired model")
    budget = {k: config["planner"][k] for k in ("robot_candidate_count", "mode_names", "samples_per_mode", "refined_mode_count")}
    for name, ep, summary in zip(names, episodes, summaries):
        if (ep.get("planner") != name or ep.get("summary") != summary or summary.get("planner") != name
                or summary.get("env_seed") != seed
                or summary.get("planner_seed") != seed + config["planner_seed_offset"]
                or ep.get("budget") != budget or ep.get("initial_state") != episodes[0].get("initial_state")
                or not isinstance(ep.get("initial_state"), dict)):
            raise ExperimentError("Episode identity, initial conditions, seeds or budget differ")
        context = ep.get("context", {})
        expected_context = {"env_seed": seed, "planner_seed": seed + config["planner_seed_offset"],
                            "time_step": config["environment"]["time_step"],
                            "episode_length": config["environment"]["episode_length"]}
        if any(context.get(k) != v for k, v in expected_context.items()):
            raise ExperimentError("Episode context differs")
        steps = summary.get("steps")
        if type(steps) is not int or not 0 < steps <= expected_context["episode_length"]:
            raise ExperimentError("Invalid episode length")
        for key in ("success", "collision_any", "timeout", "out_of_map"):
            if type(summary.get(key)) is not bool:
                raise ExperimentError(f"Missing outcome flag {key}")
        for key in ("environment_time_to_reach_goal", "geometric_path_length"):
            value = summary.get(key)
            if value is None and summary["success"]:
                raise ExperimentError(f"Successful episode has no {key}")
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                raise ExperimentError(f"Invalid {key}")
        steady = summary.get("steady_state_decision_latency")
        if not isinstance(steady, dict) or "mean" not in steady:
            raise ExperimentError("Missing steady-state decision timing")
        value = steady["mean"]
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ExperimentError("Invalid decision latency")
        if type(summary.get("freezing_events")) is not int or summary["freezing_events"] < 0:
            raise ExperimentError("Invalid freezing event count")


def aggregate(root, *, write=True):
    """Validate raw shards before deriving metrics; never merge conditions."""
    root = Path(root).expanduser().resolve()
    config = load_config(root / "run_config.json")
    result = {"protocol": config["protocol"], "conditions": {}, "complete": True, "completed_episodes": 0}
    rows = []
    expected_paths = set()
    for name, c in conditions(config).items():
        directory = root / name
        if name != "." and read_json(directory / "run_config.json") != c:
            raise ExperimentError("Condition configuration differs from parent")
        verify_snapshot(directory, c)
        if (sha256(directory / "environment.json") != c["environment"]["config_sha256"]
                or read_json(directory / "environment.json") != c["resolved_environment"]):
            raise ExperimentError("Saved simulator configuration changed")
        summaries = []
        for index, seed in enumerate(c["environment_seeds"]):
            path = directory / "shards" / f"seeds-{seed}.json"
            expected_paths.add(path)
            if path.exists():
                document = read_json(path)
                validate_document(document, c, index)
                summaries.extend(document["summaries"])
        metrics = {v["id"]: aggregate_metrics(s for s in summaries if s["planner"] == v["id"])
                   for v in c["variants"]}
        complete = len(summaries) == c["expected_episodes"]
        result["conditions"][name] = {"metrics": metrics, "completed_episodes": len(summaries),
                                      "expected_episodes": c["expected_episodes"], "complete": complete}
        result["complete"] &= complete
        result["completed_episodes"] += len(summaries)
        rows.extend({"condition": name, "model": model, **m} for model, m in metrics.items())
    if set(root.glob("**/shards/**/*.json")) - expected_paths:
        raise ExperimentError("Unexpected result shards")
    if write:
        # Derived files have separate names, leaving historical reports intact.
        write_json(root / "paper_metrics.json", result)
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        (root / "paper_metrics.csv").write_text(stream.getvalue())
    return result

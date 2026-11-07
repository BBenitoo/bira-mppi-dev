"""Full native decision capture, separate from offline rendering."""
from dataclasses import asdict
from pathlib import Path

from ..shared import artifacts, execution
from ..shared.artifacts import sha256
from . import analysis as navigation_analysis, config as navigation_config


class DecisionRecorder:
    """CPU-only buffers; candidate/mode/sample axes remain separate."""

    def __init__(self, namespace="bira_mppi"):
        self.namespace = namespace
        self.rows = {}
        self.methods = {}

    def capture(self, planner, state, step_index, command):
        import numpy as np
        from importlib import import_module
        algorithm_namespace = self.namespace + ".core" if self.namespace == "bira_mppi" else self.namespace
        build_tensor_vrc_tube = import_module(algorithm_namespace + ".vrc.geometry").build_tensor_vrc_tube

        result = planner.last_result
        if result is None:
            raise RuntimeError("Original planner did not retain its completed result")
        cpu = lambda value: value.detach().cpu().numpy().copy()
        name = planner.name
        candidates = result.robot_candidates
        prediction = result.refined_predictions
        selected = result.selected_predictions
        if selected.ndim == 3:
            selected = selected.unsqueeze(0)  # deterministic distribution: exactly one path
        row = {
            "candidate_xy": cpu(candidates.candidate_states[..., :2]),
            "candidate_costs": cpu(candidates.candidate_costs),
            "candidate_weights": cpu(result.candidate_weights),
            "refined_states": cpu(result.refined_states),
            "refined_controls": cpu(result.refined_controls),
            "refined_costs": cpu(result.refined_costs),
            "selected_mode": np.asarray(int(result.selected_mode), dtype=np.int64),
            "selected_pedestrian_samples": cpu(selected),
            "current_robot_state": state.robot_state.copy(),
            "current_pedestrian_positions": state.human_positions.copy(),
            "current_pedestrian_velocities": state.human_velocities.copy(),
            "step_index": np.asarray(step_index, dtype=np.int64),
            "simulation_time": np.asarray(step_index * (planner.time_step if self.namespace == "bira_mppi" else planner._context.time_step), dtype=np.float64),
            "requested_control": command.control.copy(),
        }
        constants = {
            "candidate_mode_ids": cpu(candidates.mode_ids),
            "human_ids": np.asarray(state.human_ids, dtype=np.int64),
            "human_radii": state.human_radii.copy(),
        }
        predictor = planner.episode_pedestrian_predictor
        has_vrc = hasattr(predictor, "vrc_params")
        method_metadata = {
            "predictor": planner.pedestrian_prediction_kind,
            "mode_names": [mode.name.lower() for mode in result.modes],
            "uncertainty_samples": selected.shape[0],
            "pedestrian_count": selected.shape[1],
            "vrc_params": asdict(predictor.vrc_params) if has_vrc else None,
            "prediction_params": asdict(predictor.prediction_params) if has_vrc else None,
            "force_params": asdict(predictor.force_params) if has_vrc else None,
            "shared_responsiveness_samples_identity_verified": hasattr(prediction, "responsiveness_samples"),
        }
        if hasattr(prediction, "responsiveness_samples"):
            samples = prediction.responsiveness_samples
            if samples is not result.candidate_predictions.responsiveness_samples:
                raise RuntimeError("Sampled and refined predictions did not share their original latent bundle")
            if samples.pedestrian_ids != state.human_ids:
                raise RuntimeError("Latent sample IDs differ from the actual observation order")
            row["responsiveness_samples"] = cpu(samples.rho_samples)
        if has_vrc:
            # Same archived pure helper, same GPU arithmetic and actual selected inputs.
            tube = build_tensor_vrc_tube(result.selected_states.unsqueeze(0),
                                         result.selected_controls.unsqueeze(0), predictor.vrc_params)
            for key in ("centers", "headings", "longitudinal_radii", "lateral_radii"):
                row[f"vrc_{key}"] = cpu(getattr(tube, key)[0])
        if name not in self.rows:
            self.rows[name] = []
            self.methods[name] = {"metadata": method_metadata, "constants": constants}
        elif method_metadata != self.methods[name]["metadata"] or any(
                not np.array_equal(value, self.methods[name]["constants"][key])
                for key, value in constants.items()):
            raise RuntimeError(f"Decision schema/ID configuration changed within {name}")
        if step_index != len(self.rows[name]):
            raise RuntimeError(f"Decision indices are not contiguous for {name}")
        if not np.array_equal(row["refined_states"][:, 0, :],
                              np.broadcast_to(row["current_robot_state"], (len(result.modes), 3))):
            raise RuntimeError("Recorded refined trajectories do not start at the pre-action pose")
        if not np.array_equal(row["requested_control"], row["refined_controls"][int(result.selected_mode), 0]):
            raise RuntimeError("Recorded selected first control differs from the executed command")
        self.rows[name].append(row)

    def save(self, destination, document, cfg):
        import numpy as np

        methods = {}
        for ep in document["episodes"]:
            name = ep["planner"]
            rows = self.rows.pop(name)
            if len(rows) != ep["summary"]["steps"]:
                raise RuntimeError(f"Decision count differs for {name}")
            arrays = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
            arrays.update(self.methods[name]["constants"])
            for key, value in arrays.items():
                if not np.isfinite(value).all():
                    raise RuntimeError(f"Non-finite recorded data: {name}/{key}")
            if arrays["candidate_xy"].shape[1:3] != (cfg["planner"]["robot_candidate_count"], cfg["planner"]["horizon"] + 1):
                raise RuntimeError("Recorded candidate dimensions differ from saved configuration")
            if not np.array_equal(arrays["selected_mode"], arrays["refined_costs"].argmin(axis=1)):
                raise RuntimeError("Selected modes do not minimize the genuine refined costs")
            for mode_index in range(len(cfg["planner"]["mode_names"])):
                weight_sums = arrays["candidate_weights"][:, arrays["candidate_mode_ids"] == mode_index].sum(axis=1)
                if not np.allclose(weight_sums, 1, rtol=1e-5, atol=1e-6):
                    raise RuntimeError("Recorded candidate weights do not normalize within each mode")
            replay_frames = ep["replay_trace"]["frames"]
            arrays["applied_control"] = np.asarray([frame["applied_control"] for frame in replay_frames], dtype=np.float32)
            if not np.allclose(arrays["requested_control"], arrays["applied_control"], rtol=0, atol=1e-6):
                raise RuntimeError(f"Native applied control differs beyond runner tolerance: {name}")
            for i, frame in enumerate(replay_frames):
                prestate = ep["initial_state"] if i == 0 else replay_frames[i - 1]["state"]
                if (arrays["current_robot_state"][i].tolist() != prestate["robot_state"]
                        or arrays["current_pedestrian_positions"][i].tolist() != [h["position"] for h in prestate["humans"]]
                        or arrays["applied_control"][i].tolist() != frame["applied_control"]):
                    raise RuntimeError(f"Planning pre-action pose is misaligned with executed replay: {name}/{i}")
            target = destination / f"{name}.npz"
            if target.exists():
                raise FileExistsError(target)
            temporary = target.with_suffix(".npz.tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            temporary.replace(target)
            methods[name] = {
                **self.methods[name]["metadata"], "file": target.name,
                "sha256": sha256(target), "decision_count": len(rows),
                "array_shapes": {key: list(value.shape) for key, value in arrays.items()},
                "array_dtypes": {key: str(value.dtype) for key, value in arrays.items()},
                "variant_config": cfg["variant_configs"][name],
            }
            print(f"Saved {name}: {len(rows)} genuine decisions, {target.stat().st_size / 1e6:.1f} MB", flush=True)
        return methods


def record(source, destination, *, condition="avoid00", seed=1030, reference_replay=None,
           allow_runtime_change=False):
    """Replay the archived implementation in the original three-model order.

    A legacy archive is imported under its original namespace. Current archives
    must match the installed source. Capture only observes completed decisions.
    """
    import importlib
    import json
    import math
    import os
    import sys
    import tarfile
    from pathlib import PurePosixPath

    source, destination = Path(source).resolve() / condition, Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Recording destination already exists: {destination}")
    config = navigation_config.load_config(source / "run_config.json")
    artifacts.verify_snapshot(source, config)
    if seed not in config["environment_seeds"]:
        raise artifacts.ExperimentError("Seed is absent from saved protocol")
    original = artifacts.read_json(source / "shards" / f"seeds-{seed}.json")
    index = config["environment_seeds"].index(seed)
    navigation_analysis.validate_document(original, config, index)
    if artifacts.sha256(source / "environment.json") != config["environment"]["config_sha256"]:
        raise artifacts.ExperimentError("Original simulator file changed")
    destination.mkdir(parents=True)
    restored = destination / "source"
    with tarfile.open(source / "snapshot.tar") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if not member.isfile() or name.is_absolute() or ".." in name.parts:
                raise artifacts.ExperimentError("Unsafe snapshot path")
            target = restored / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.extractfile(member).read())
    legacy_namespace = "vrc" + "_nav"
    namespace = legacy_namespace if (restored / "src" / legacy_namespace).exists() else "bira_mppi"
    if namespace == "bira_mppi":
        # This package is already imported by -m; disallow mixed source trees.
        current = Path(__file__).resolve().parents[2]
        for path in (restored / "src" / namespace).rglob("*.py"):
            candidate = current / path.relative_to(restored / "src" / namespace)
            if not candidate.exists() or sha256(candidate) != sha256(path):
                raise artifacts.ExperimentError("Archived source differs from installed package; run this archive in an isolated checkout")
    elif namespace in sys.modules:
        raise artifacts.ExperimentError("Legacy package already loaded; start a fresh Python process")
    sys.path.insert(0, str(restored / "src"))
    os.environ["PROJECT_ROOT"] = str(restored)
    os.environ["VRC" + "_NAV_PROJECT_ROOT"] = str(restored)
    api = importlib.import_module(namespace + ".socnav.evaluation")
    runtime = importlib.import_module(namespace + ".socnav.runtime")
    current_runtime = runtime.collect_runtime_metadata(runtime.resolve_device(config["device"]))
    fields = ("implementation_sha256", "python", "torch", "torch_cuda_runtime", "cudnn", "numpy", "gymnasium",
              "socnavgym", "socnavgym_commit", "socnavgym_human_goal_policy", "pyrvo2", "rvo2_module", "device", "cuda_device")
    mismatch = {k: {"saved": config["runtime"].get(k), "current": current_runtime.get(k)}
                for k in fields if config["runtime"].get(k) != current_runtime.get(k)}
    if mismatch and not allow_runtime_change:
        raise artifacts.ExperimentError("Original runtime differs: " + json.dumps(mismatch))
    request = execution.evaluation_request(config, source / "environment.json", seed, index, record=True, namespace=namespace)
    recorder = DecisionRecorder(namespace)
    original_factories = api._planner_factories

    def factories(*args, **kwargs):
        wrapped = {}
        for name, factory in original_factories(*args, **kwargs).items():
            def make(factory=factory):
                planner = factory()
                planner.retain_full_result = True
                native_plan = planner.plan

                def plan(state, step_index):
                    command = native_plan(state, step_index)
                    try:
                        recorder.capture(planner, state, step_index, command)
                    finally:
                        planner._last_result = None
                    return command

                planner.plan = plan
                return planner
            wrapped[name] = make
        return wrapped

    api._planner_factories = factories
    try:
        document = api.run_evaluation(request)
    finally:
        api._planner_factories = original_factories
    differences = []
    if document["execution_orders"] != original["execution_orders"]:
        differences.append("execution order")
    if len(document["episodes"]) != len(original["episodes"]):
        differences.append("episode count")
    for key in ("variants", "variant_configs", "robot_force_params"):
        if document["metadata"].get(key) != config[key]:
            differences.append(f"resolved metadata/{key}")
    for ep, old in zip(document["episodes"], original["episodes"]):
        for key in ("planner", "initial_state", "context", "budget"):
            if ep[key] != old[key]:
                differences.append(f"{ep['planner']}/{key}")
        for key, target in old["summary"].items():
            if key == "steady_state_decision_latency":
                continue
            actual = ep["summary"].get(key)
            equal = (isinstance(actual, (float, int)) and math.isclose(actual, target, rel_tol=1e-6, abs_tol=1e-6)
                     if type(target) is float else actual == target)
            if not equal:
                differences.append(f"{ep['planner']}/summary/{key}")
    exact_reference = None
    if reference_replay:
        reference = artifacts.read_json(reference_replay)
        exact_reference = len(document["episodes"]) == len(reference["episodes"])
        if not exact_reference:
            differences.append("reference/episode count")
        for ep, old in zip(document["episodes"], reference["episodes"]):
            for key in ("planner", "initial_state", "context", "budget", "replay_trace"):
                if ep[key] != old[key]:
                    exact_reference = False
                    differences.append(f"reference/{ep['planner']}/{key}")
    artifacts.write_json(destination / "replay.json", document, exclusive=True)
    artifacts.write_json(destination / "run_config.json", config, exclusive=True)
    validation = {"matches_original": not differences and not mismatch,
                  "navigation_summary_differences": differences, "runtime_differences": mismatch,
                  "exact_reference_controls_and_poses": exact_reference,
                  "limitation": "Original summary-only shards do not establish direct pose equality; reference replay is optional."}
    artifacts.write_json(destination / "validation.json", validation, exclusive=True)
    if differences:
        raise artifacts.ExperimentError("Episode regression differs; failed recording retained for inspection: " + ", ".join(differences))
    methods = recorder.save(destination, document, config)
    initial = document["episodes"][0]["initial_state"]
    e, p = config["environment"], config["planner"]
    metadata = {"schema_version": 1, "condition": condition, "seed": seed,
                "prob_to_avoid_robot": e["prob_to_avoid_robot"], "simulation_dt": e["time_step"],
                "horizon": p["horizon"], "robot_candidate_count": p["robot_candidate_count"],
                "mode_names": p["mode_names"], "robot_radius": initial["robot_radius"],
                "goal_position": initial["goal"], "goal_radius": initial["goal_radius"], "methods": methods,
                "replay_sha256": sha256(destination / "replay.json"),
                "source": {"run_config_sha256": sha256(source / "run_config.json"),
                           "original_shard_sha256": sha256(source / "shards" / f"seeds-{seed}.json"),
                           "snapshot_sha256": sha256(source / "snapshot.tar"), "runtime": current_runtime},
                "capture": "Native completed MPPI result; selected VRC from native geometry helper on actual GPU tensors; no resampling"}
    artifacts.write_json(destination / "metadata.json", metadata, exclusive=True)
    return metadata

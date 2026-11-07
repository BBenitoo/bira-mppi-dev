"""Offline Fig. 3 rendering from immutable native arrays and executed replay."""
from pathlib import Path

import numpy as np

from ..shared import artifacts
from . import config as navigation_config


KEY = "mode-mppi-vrc-fep-mean-cvar"
COLORS = ("#B95179", "#D09336", "#8164AF", "#4D9A93", "#BD6745",
          "#757DB1", "#98A24F", "#BE82A3", "#5A96AB", "#AB976B")


def load_recording(directory, *, allow_unverified=False):
    directory = Path(directory)
    meta = artifacts.read_json(directory / "metadata.json")
    validation = artifacts.read_json(directory / "validation.json")
    if not validation["matches_original"] and not allow_unverified:
        raise artifacts.ExperimentError("Recording did not pass original-episode validation")
    method = meta["methods"][KEY]
    if Path(method["file"]).name != method["file"]:
        raise artifacts.ExperimentError("Unsafe recording filename")
    path = directory / method["file"]
    if artifacts.sha256(path) != method["sha256"]:
        raise artifacts.ExperimentError("Recorded array hash differs")
    if "replay_sha256" in meta and artifacts.sha256(directory / "replay.json") != meta["replay_sha256"]:
        raise artifacts.ExperimentError("Executed replay hash differs")
    document = artifacts.read_json(directory / "replay.json")
    episodes = [e for e in document["episodes"] if e["planner"] == KEY and e["context"]["env_seed"] == meta["seed"]]
    if len(episodes) != 1:
        raise artifacts.ExperimentError("Expected one BIRA episode matching metadata")
    episode = episodes[0]
    with np.load(path, allow_pickle=False) as packed:
        data = {key: packed[key] for key in packed.files}
    steps, horizon = episode["summary"]["steps"], meta["horizon"]
    modes, people = len(meta["mode_names"]), len(episode["initial_state"]["humans"])
    shapes = {"candidate_xy": (steps, meta["robot_candidate_count"], horizon + 1, 2),
              "candidate_costs": (steps, meta["robot_candidate_count"]),
              "candidate_weights": (steps, meta["robot_candidate_count"]),
              "candidate_mode_ids": (meta["robot_candidate_count"],),
              "refined_states": (steps, modes, horizon + 1, 3), "refined_controls": (steps, modes, horizon, 2),
              "refined_costs": (steps, modes), "selected_mode": (steps,),
              "current_robot_state": (steps, 3), "current_pedestrian_positions": (steps, people, 2),
              "human_ids": (people,), "human_radii": (people,), "simulation_time": (steps,), "step_index": (steps,),
              "requested_control": (steps, 2), "applied_control": (steps, 2),
              "vrc_centers": (steps, horizon + 1, 2), "vrc_headings": (steps, horizon + 1, 2),
              "vrc_longitudinal_radii": (steps, horizon + 1), "vrc_lateral_radii": (steps, horizon + 1)}
    for name, shape in shapes.items():
        if name not in data or data[name].shape != shape or not np.isfinite(data[name]).all():
            raise artifacts.ExperimentError(f"Invalid recorded array {name}: expected {shape}")
    samples = data.get("selected_pedestrian_samples")
    if (samples is None or samples.ndim != 5 or samples.shape[0] != steps or samples.shape[2:] != (people, horizon, 2)
            or samples.shape[1] != method["uncertainty_samples"] or not np.isfinite(samples).all()):
        raise artifacts.ExperimentError("Invalid genuine pedestrian samples")
    frames = episode["replay_trace"]["frames"]
    if len(frames) != steps:
        raise artifacts.ExperimentError("Replay and planning decision counts differ")
    states = [episode["initial_state"]] + [f["state"] for f in frames]
    robot = np.asarray([s["robot_state"] for s in states])
    humans = np.asarray([[h["position"] for h in s["humans"]] for s in states])
    ids = data["human_ids"].tolist()
    if any([h["id"] for h in s["humans"]] != ids for s in states):
        raise artifacts.ExperimentError("Pedestrian ID order changed")
    selected = data["selected_mode"].astype(int)
    first = data["refined_controls"][np.arange(steps), selected, 0]
    checks = [np.array_equal(data["step_index"], np.arange(steps)),
              np.allclose(data["simulation_time"], np.arange(steps) * meta["simulation_dt"]),
              np.allclose([f["simulation_time"] for f in frames], np.arange(1, steps + 1) * meta["simulation_dt"]),
              np.array_equal(data["current_robot_state"], robot[:-1]),
              np.array_equal(data["current_pedestrian_positions"], humans[:-1]),
              np.array_equal(selected, data["selected_mode"]),
              np.array_equal(selected, data["refined_costs"].argmin(axis=1)),
              np.array_equal(first, data["requested_control"]),
              np.allclose(first, data["applied_control"], atol=2e-6, rtol=0),
              np.allclose(data["applied_control"], [f["applied_control"] for f in frames], atol=2e-6, rtol=0),
              np.allclose(data["candidate_xy"][:, :, 0], robot[:-1, None, :2], atol=2e-6),
              np.allclose(data["refined_states"][:, :, 0], robot[:-1, None], atol=2e-6),
              np.allclose(np.linalg.norm(data["vrc_headings"], axis=-1), 1, atol=1e-6),
              (data["vrc_longitudinal_radii"] > 0).all(), (data["vrc_lateral_radii"] > 0).all()]
    for mode in range(modes):
        mask = data["candidate_mode_ids"] == mode
        checks.extend([mask.any(), np.allclose(data["candidate_weights"][:, mask].sum(axis=1), 1, atol=1e-5)])
    if not all(checks):
        raise artifacts.ExperimentError("Recorded geometry, selection, clocks or executed replay are misaligned")
    return meta, episode, data, robot, humans


def plot(recording, output, *, times=None, formats=("png", "pdf"), dpi=300, bounds=None, allow_unverified=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle, Ellipse
    meta, episode, data, robot, humans = load_recording(recording, allow_unverified=allow_unverified)
    times = navigation_config.protocols()["figure3"]["times_seconds"] if times is None else times
    indices = [round(t / meta["simulation_dt"]) for t in times]
    if any(i < 0 or i >= len(data["simulation_time"]) or not np.isclose(data["simulation_time"][i], t, atol=1e-7)
           for i, t in zip(indices, times)):
        raise artifacts.ExperimentError("Snapshot time is not a recorded pre-action decision")
    if not set(formats) <= {"png", "pdf"} or not formats:
        raise artifacts.ExperimentError("Formats must be png and/or pdf")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    exports = []
    for index, timestamp in zip(indices, times):
        fig, axis = plt.subplots(figsize=(3.4, 3.4))
        selected = int(data["selected_mode"][index])
        plan = data["refined_states"][index, selected, :, :2]
        axis.add_collection(LineCollection(data["candidate_xy"][index], colors="#879bb3", linewidths=.3, alpha=.16))
        axis.plot(robot[:index + 1, 0], robot[:index + 1, 1], "--", color="#666b72", lw=1)
        for k in range(0, meta["horizon"] + 1, 10):
            heading = data["vrc_headings"][index, k]
            axis.add_patch(Ellipse(data["vrc_centers"][index, k],
                2 * data["vrc_longitudinal_radii"][index, k], 2 * data["vrc_lateral_radii"][index, k],
                angle=np.degrees(np.arctan2(heading[1], heading[0])), color="#64c6e2", alpha=.13))
        predictions = data["selected_pedestrian_samples"][index]
        gap = np.linalg.norm(predictions.mean(axis=0) - plan[None, 1:], axis=-1) - meta["robot_radius"] - data["human_radii"][:, None]
        focus = np.argsort(gap.min(axis=1), kind="stable")[:3]
        sample_indices = np.unique(np.linspace(0, len(predictions) - 1, min(5, len(predictions))).round().astype(int))
        for p, human_id in enumerate(data["human_ids"]):
            color = COLORS[p % len(COLORS)]
            axis.add_patch(Circle(humans[index, p], data["human_radii"][p], fc=color, alpha=.72, ec="white", lw=.4, zorder=5))
            axis.text(*humans[index, p], str(human_id), color="white", fontsize=6, ha="center", va="center", zorder=6)
            if p in focus:
                paths = np.concatenate((np.broadcast_to(humans[index, p], (len(sample_indices), 1, 2)), predictions[sample_indices, p]), axis=1)
                axis.add_collection(LineCollection(paths, colors=color, lw=.55, alpha=.65))
        axis.plot(plan[:, 0], plan[:, 1], color="#142f50", lw=1.7)
        axis.add_patch(Circle(robot[index, :2], meta["robot_radius"], color="#142f50", zorder=7))
        axis.scatter(*meta["goal_position"], marker="*", color="#289567", s=55, zorder=7)
        if bounds is None:
            points = np.concatenate((robot[max(0, index - 50):index + 1, :2], humans[index], plan, np.asarray(meta["goal_position"])[None]))
            lo, hi = points.min(axis=0) - .6, points.max(axis=0) + .6
            center, half = (lo + hi) / 2, max(hi - lo) / 2
            limits = (center[0] - half, center[0] + half, center[1] - half, center[1] + half)
        else:
            limits = bounds
        axis.set(xlim=limits[:2], ylim=limits[2:], xlabel="x (m)", ylabel="y (m)", aspect="equal", title=f"{timestamp:g} s")
        axis.grid(alpha=.25)
        fig.tight_layout()
        try:
            for extension in formats:
                target = output / f"figure3_{timestamp:04.1f}s.{extension}"
                fig.savefig(target, dpi=dpi, bbox_inches="tight")
                exports.append(str(target))
        finally:
            plt.close(fig)
    artifacts.write_json(output / "figure3_manifest.json", {"recording": str(Path(recording).resolve()),
        "recording_metadata_sha256": artifacts.sha256(Path(recording) / "metadata.json"),
        "times_seconds": times, "decision_indices": indices, "files": exports,
        "source_validated": not allow_unverified, "predictions": "five recorded joint sample indices; three nearest forecast surface gaps"})
    return exports

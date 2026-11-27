"""Generate the full Figure 3 navigation demo. Run with python demo_navigation.py."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.animation import FFMpegWriter

from bira_mppi.experiments.navigation import config, plotting, recording, run
from bira_mppi.experiments.shared import artifacts
from bira_mppi.paths import PROJECT_ROOT


CONDITION = "avoid00"
SEED = 1030
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "demo-avoid00-seed1030"


def single_scene_config():
    """Keep all three matched Table I planners and their original settings."""
    table = config.paper_navigation_config("table1")
    case = table["conditions"][CONDITION]
    # In the 50-seed protocol, index 30 has the same planner order as index 0.
    case["environment_seeds"] = [SEED]
    case["expected_episodes"] = len(case["variants"])
    table.update(conditions={CONDITION: case}, environment_seeds=[SEED],
                 expected_episodes=case["expected_episodes"])
    return table


def write_video(recording: Path, output: Path) -> None:
    """Render the initial state, every planner decision, and the terminal state."""
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Ellipse, Patch

    meta, episode, data, robot, humans = plotting.load_recording(recording)
    goal = np.asarray(meta["goal_position"])
    radius = meta["robot_radius"]
    dt = meta["simulation_dt"]
    steps = episode["summary"]["steps"]
    navy, teal, green = "#142f50", "#377e87", "#289567"

    fig = Figure(figsize=(9.6, 7.2), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes((.075, .10, .62, .81), aspect="equal")
    # Keep the camera fixed and allow for the bodies at the edges of the scene.
    points = np.vstack((robot[:, :2], humans.reshape(-1, 2), goal))
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    half = max(high - low) / 2 + max(radius, *data["human_radii"], meta["goal_radius"]) + .35
    ax.set(xlim=(center[0] - half, center[0] + half), ylim=(center[1] - half, center[1] + half),
           xlabel="x (m)", ylabel="y (m)")
    ax.set_axisbelow(True)
    ax.grid(color="#e2e7eb", linewidth=.7)
    ax.tick_params(color="#9aa8b4", labelcolor="#4e6071")
    for spine in ax.spines.values():
        spine.set_color("#c3cdd5")

    fig.text(.075, .94, "BIRA-MPPI navigation", fontsize=19, weight="bold", color=navy)
    fig.text(.73, .94, f"{meta['condition']}  /  seed {meta['seed']}", fontsize=12, color=navy)
    fig.text(.73, .80, "Simulation time", fontsize=10, color="#526575")
    clock = fig.text(.73, .74, "", fontsize=22, color=navy)
    status_label = fig.text(.73, .64, "Selected mode", fontsize=10, color="#526575")
    status = fig.text(.73, .59, "", fontsize=15, weight="bold", color=navy)

    candidates = ax.add_collection(LineCollection([], colors="#879bb3", linewidths=.45, alpha=.08, zorder=1))
    forecasts = ax.add_collection(LineCollection([], linewidths=.9, alpha=.65, zorder=3))
    history, = ax.plot([], [], "--", color=teal, lw=1.9, zorder=4)
    plan, = ax.plot([], [], color=navy, lw=2.2, zorder=5)
    ax.add_patch(Circle(goal, meta["goal_radius"], fc=green, ec=green, alpha=.16))
    goal_marker, = ax.plot(*goal, "*", color=green, ms=12, zorder=6)
    body = ax.add_patch(Circle(robot[0, :2], radius, fc=navy, ec="white", lw=.8, zorder=8))
    heading, = ax.plot([], [], color="white", lw=1.4, solid_capstyle="round", zorder=9)
    colors = [plotting.COLORS[i % len(plotting.COLORS)] for i in range(humans.shape[1])]
    people = [ax.add_patch(Circle(pos, r, fc=color, ec="white", lw=.7, zorder=6))
              for pos, r, color in zip(humans[0], data["human_radii"], colors)]
    labels = [ax.text(*pos, str(person_id), ha="center", va="center", fontsize=7, color="white", zorder=7)
              for pos, person_id in zip(humans[0], data["human_ids"])]
    horizon_indices = range(0, meta["horizon"] + 1, 10)
    envelopes = [ax.add_patch(Ellipse((0, 0), 0, 0, fc="#64c6e2", alpha=.26, zorder=2))
                 for _ in horizon_indices]
    robot_key = Line2D([], [], linestyle="none", marker="o", color=navy)
    person_key = Line2D([], [], linestyle="none", marker="o", color=colors[0])
    candidate_key = Line2D([], [], color="#879bb3", lw=1)
    forecast_key = Line2D([], [], color=colors[0], lw=1)
    fig.legend([robot_key, person_key, goal_marker, history, plan, candidate_key, forecast_key, Patch(fc="#b1e3ef")],
               ["Robot", "Pedestrian", "Goal", "Executed path", "Selected plan", "Candidate plans", "Pedestrian forecasts", "VRC envelope"],
               bbox_to_anchor=(.72, .50), loc="upper left", frameon=False, labelspacing=.85, fontsize=10)

    samples = data["selected_pedestrian_samples"]
    sample_ids = np.unique(np.linspace(0, samples.shape[1] - 1, min(5, samples.shape[1])).round().astype(int))
    writer = FFMpegWriter(fps=1 / dt, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"])
    with writer.saving(fig, str(output), dpi=100):
        for i, (pose, positions) in enumerate(zip(robot, humans)):
            history.set_data(robot[:i + 1, 0], robot[:i + 1, 1])
            body.center = pose[:2]
            tip = pose[:2] + radius * .85 * np.array([np.cos(pose[2]), np.sin(pose[2])])
            heading.set_data([pose[0], tip[0]], [pose[1], tip[1]])
            for person, label, pos in zip(people, labels, positions):
                person.center = pos
                label.set_position(pos)
            clock.set_text(f"{i * dt:.1f} s")
            if i < steps:
                selected = int(data["selected_mode"][i])
                path = data["refined_states"][i, selected, :, :2]
                plan.set_data(path[:, 0], path[:, 1])
                status.set_text(meta["mode_names"][selected].replace("_", " ").capitalize())
                candidates.set_segments(data["candidate_xy"][i])
                for patch, k in zip(envelopes, horizon_indices):
                    direction = data["vrc_headings"][i, k]
                    patch.center = data["vrc_centers"][i, k]
                    patch.width = 2 * data["vrc_longitudinal_radii"][i, k]
                    patch.height = 2 * data["vrc_lateral_radii"][i, k]
                    patch.angle = np.degrees(np.arctan2(direction[1], direction[0]))

                # Figure 3 shows five recorded joint samples for the three closest forecast gaps.
                prediction = samples[i]
                gap = np.linalg.norm(prediction.mean(axis=0) - path[None, 1:], axis=-1)
                gap -= radius + data["human_radii"][:, None]
                focus = np.argsort(gap.min(axis=1), kind="stable")[:3]
                segments, segment_colors = [], []
                for p in focus:
                    starts = np.broadcast_to(positions[p], (len(sample_ids), 1, 2))
                    segments.extend(np.concatenate((starts, prediction[sample_ids, p]), axis=1))
                    segment_colors.extend([colors[p]] * len(sample_ids))
                forecasts.set_segments(segments)
                forecasts.set_color(segment_colors)
            else:
                # The last action produced this state. There is no subsequent decision.
                for artist in (plan, candidates, forecasts, *envelopes):
                    artist.set_visible(False)
                status_label.set_text("Episode result")
                summary = episode["summary"]
                outcomes = (("success", "Goal reached"), ("collision_any", "Collision"),
                            ("out_of_map", "Out of bounds"), ("timeout", "Timed out"))
                status.set_text(next((label for key, label in outcomes if summary.get(key)), "Finished"))
            writer.grab_frame()


def generate_demo(output_dir: Path):
    output_dir = output_dir.expanduser().resolve()
    if not FFMpegWriter.isAvailable():
        raise RuntimeError("Install FFmpeg with the libx264 encoder to export the MP4.")
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = output_dir / "recording"
    if capture.exists():
        print(f"Using saved recording in {capture}", flush=True)
        metadata = artifacts.read_json(capture / "metadata.json")
    else:
        table_dir = output_dir / "table1"
        print(f"Running Table I for {CONDITION}, seed {SEED}", flush=True)
        run.run(single_scene_config(), table_dir)
        print("Recording the three planners and checking their episode results", flush=True)
        with TemporaryDirectory(dir=output_dir) as scratch:
            staged = Path(scratch) / "recording"
            metadata = recording.record(table_dir, staged, condition=CONDITION, seed=SEED)
            staged.rename(capture)
    if (metadata["condition"], metadata["seed"]) != (CONDITION, SEED):
        raise ValueError(f"Expected {CONDITION} / seed {SEED} in {capture}")

    # A shorter episode on another runtime can end before a paper snapshot.
    steps = metadata["methods"][plotting.KEY]["decision_count"]
    times = [t for t in config.protocols()["figure3"]["times_seconds"]
             if round(t / metadata["simulation_dt"]) < steps]
    plotting.plot(capture, output_dir / "figure3", times=times or [0.0])
    video = output_dir / f"{CONDITION}-seed{SEED}.mp4"
    print(f"Rendering {steps + 1} BIRA-MPPI frames", flush=True)
    with TemporaryDirectory(dir=output_dir) as scratch:
        staged = Path(scratch) / video.name
        write_video(capture, staged)
        staged.replace(video)
    return video


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="demo artifacts directory (default: %(default)s)")
    print(generate_demo(parser.parse_args().output_dir))

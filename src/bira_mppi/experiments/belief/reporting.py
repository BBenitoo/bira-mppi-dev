"""Write derived JSON, CSV and Markdown belief reports."""
from __future__ import annotations
import csv
import json
from pathlib import Path
from typing import Any


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                          for key, value in row.items()} for row in rows)


def save_belief_report(summary: dict[str, Any], output_dir: Path | str, plots: bool = True) -> list[Path]:
    """Write regenerable derived report artifacts; raw episode files are untouched."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "belief_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    paths = [summary_path]
    all_pedestrian_rows = []
    all_episode_rows = []
    for checkpoint, section in {"terminal": summary["terminal"], **summary["checkpoints"]}.items():
        all_pedestrian_rows.extend(section["pedestrian_rows"])
        all_episode_rows.extend({"checkpoint": checkpoint, **row} for row in section["episode_rows"])
    curve_rows = [{"prob_to_avoid_robot": float(p), **point}
                  for p, points in summary["learning_curve"]["conditions"].items() for point in points]
    coverage_rows = [{"checkpoint": int(n), "prob_to_avoid_robot": float(p), **record}
                     for n, section in summary["checkpoints"].items()
                     for p, record in section["coverage"]["per_condition"].items()]
    for filename, rows in (("belief_snapshots.csv", all_pedestrian_rows), ("episode_belief_means.csv", all_episode_rows),
                           ("belief_learning_curve.csv", curve_rows), ("checkpoint_coverage.csv", coverage_rows)):
        path = output / filename
        _write_csv(path, rows)
        paths.append(path)
    completion = summary["completion"]
    lines = ["# BIRA-MPPI belief separation", "",
             f"Completed episodes: {completion['completed_episode_count']}/{completion['expected_episode_count']}. "
             f"Complete paired seeds: {len(completion['complete_paired_seeds'])}.", "",
             "ORCA avoidance probability is a simulator condition, not ground-truth VRC responsiveness.", "",
             "Terminal results retain every pedestrian, including never-updated beliefs, regardless of navigation outcome. "
             "During partial runs, each condition uses only its available completed episodes; paired checkpoints require all conditions.", "",
             "Pedestrians are averaged within each episode, then episodes are averaged with equal weight. "
             "Intervals are pointwise 95% percentile bootstrap confidence intervals over seeds, not individual posterior uncertainty. "
             "The same resamples are used across paired conditions. No inferential interval is estimated with fewer than two seeds.", "",
             "| Analysis | p | Seeds | Pedestrians | Never updated | Mean | 95% CI |", "|---|---:|---:|---:|---:|---:|---|"]
    for name, section in {"Terminal": summary["terminal"], **{f"Update {n}": item for n, item in summary["checkpoints"].items()}}.items():
        for p, record in section["conditions"].items():
            mean = "N/A" if record["mean"] is None else f"{record['mean']:.4f}"
            interval = "N/A" if record["ci95"] is None else f"[{record['ci95'][0]:.4f}, {record['ci95'][1]:.4f}]"
            lines.append(f"| {name} | {p} | {record['episode_count']} | {record['pedestrian_count']} | {record['never_updated_count']} | {mean} | {interval} |")
    lines.extend(["", "## Navigation outcomes", "",
                  "Event counts are not necessarily mutually exclusive. Runner cutoffs identify shortened smoke runs.", "",
                  "| p | Episodes | Success | Collision | Timeout | Out of map | Runner cutoff |",
                  "|---:|---:|---:|---:|---:|---:|---:|"])
    for p, record in summary["navigation_outcomes"].items():
        lines.append(f"| {p} | {record['episode_count']} | {record['success']} | {record['collision_any']} | "
                     f"{record['timeout']} | {record['out_of_map']} | {record['runner_limit_reached']} |")
    lines.extend(["", "## Paired differences", "",
                  "Differences use only seeds present in every condition for the specified analysis; units are responsiveness mean.", "",
                  "| Analysis | Higher p minus lower p | Paired seeds | Mean difference | 95% CI |",
                  "|---|---|---:|---:|---|"])
    for name, section in {"Terminal": summary["terminal"], **{f"Update {n}": item for n, item in summary["checkpoints"].items()}}.items():
        for record in section["paired_differences"]:
            mean = "N/A" if record["mean"] is None else f"{record['mean']:.4f}"
            interval = "N/A" if record["ci95"] is None else f"[{record['ci95'][0]:.4f}, {record['ci95'][1]:.4f}]"
            lines.append(f"| {name} | {record['higher_probability']:g} minus {record['lower_probability']:g} | "
                         f"{record['episode_count']} | {mean} | {interval} |")
    lines.extend(["", "## Checkpoint coverage", "",
                  "Checkpoints retain the same pedestrian IDs only when every condition reaches the requested number of effective updates. "
                  "This is selection after interaction and describes sufficiently observed encounters; it cannot replace the terminal analysis.", "",
                  "| Update | Condition | Reached / observed IDs | Coverage of observed IDs | Coverage of planned IDs |", "|---:|---|---:|---:|---:|"])
    for n, section in summary["checkpoints"].items():
        coverage = section["coverage"]
        for p, record in coverage["per_condition"].items():
            fraction = record["fraction_of_observed_pedestrians"]
            observed = "N/A" if fraction is None else f"{fraction:.1%}"
            lines.append(f"| {n} | p={p} | {record['reached_pedestrian_count']} / {record['observed_pedestrian_count']} | {observed} | {record['fraction_of_planned_pedestrians']:.1%} |")
        paired = coverage["paired"]
        lines.append(f"| {n} | Paired ({paired['retained_seed_count']} seeds) | {paired['retained_pedestrian_count']} / {3 * paired['complete_paired_seed_count']} | "
                     f"{('N/A' if paired['fraction_of_completed_paired_pedestrians'] is None else format(paired['fraction_of_completed_paired_pedestrians'], '.1%'))} | {paired['fraction_of_planned_pedestrians']:.1%} |")
    lines.extend(["", "The curve uses the fixed paired cohort reaching the primary checkpoint for every point, including the prior.", ""])
    if plots:
        lines.extend(["[Fig. 4 PNG](figure4_belief.png) · [PDF](figure4_belief.pdf)", ""])
    report_path = output / "belief_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    paths.append(report_path)
    if plots:
        from .plotting import plot
        paths.extend(plot(summary, output))
    return paths

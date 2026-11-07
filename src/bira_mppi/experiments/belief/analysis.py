"""Paired, episode-weighted belief statistics and offline record validation.

The simulator avoidance probability is a condition, not the latent VRC response.
Posterior distributions describe the underlying Gaussians, rather than the
bounded responsiveness samples used for planning.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from ..shared.artifacts import (
    ExperimentError, read_json, verify_belief_snapshot, write_json as _write_json,
)
from .data import extract_belief_episode, _verify_pair, _validate_saved_episode


def _pkey(probability: float) -> str:
    return f"{probability:g}"


def _mean_interval(values: Sequence[float], samples: int, seed: int) -> dict[str, Any]:
    """Bootstrap seeds/episodes; a singleton has no inferential interval."""
    data = np.asarray(values, dtype=np.float64)
    if not len(data):
        return {"mean": None, "ci95": None, "episode_count": 0}
    interval = None
    if len(data) > 1:
        # Resetting this RNG reuses identical seed draws across paired conditions
        # and across learning-curve n; values are always in sorted seed order.
        indices = np.random.default_rng(seed).integers(len(data), size=(samples, len(data)))
        interval = np.quantile(data[indices].mean(axis=1), [0.025, 0.975]).tolist()
    return {"mean": float(data.mean()), "ci95": interval, "episode_count": len(data)}


def _snapshot(row: dict[str, Any], episode: dict[str, Any], checkpoint: str) -> dict[str, Any]:
    result = {
        "env_seed": int(episode["env_seed"]),
        "prob_to_avoid_robot": float(episode["prob_to_avoid_robot"]),
        "checkpoint": checkpoint,
        **row,
        "ever_updated": int(row["effective_updates"]) > 0,
    }
    for key in ("success", "collision_any", "timeout", "out_of_map"):
        result[key] = bool(episode.get("summary", {}).get(key, False))
    return result


def _episode_statistics(
    rows: list[dict[str, Any]], probabilities: tuple[float, ...],
    *, bootstrap_samples: int, bootstrap_seed: int,
) -> dict[str, Any]:
    """Equal pedestrians within episodes, then equal episodes within conditions."""
    grouped: dict[tuple[int, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["env_seed"]), float(row["prob_to_avoid_robot"])].append(row)
    episode_rows = []
    for (seed, probability), selected in sorted(grouped.items()):
        episode_rows.append({
            "env_seed": seed, "prob_to_avoid_robot": probability,
            "pedestrian_count": len(selected),
            "pedestrian_ids": sorted(row["pedestrian_id"] for row in selected),
            "mean_mu_rho": float(np.mean([row["mu_rho"] for row in selected])),
            "mean_var_rho": float(np.mean([row["var_rho"] for row in selected])),
            "never_updated_count": sum(not row["ever_updated"] for row in selected),
        })
    by_p = {
        p: {row["env_seed"]: row["mean_mu_rho"] for row in episode_rows
            if row["prob_to_avoid_robot"] == p}
        for p in probabilities
    }
    conditions = {}
    for p, values in by_p.items():
        selected = [row for row in rows if row["prob_to_avoid_robot"] == p]
        conditions[_pkey(p)] = {
            **_mean_interval([values[s] for s in sorted(values)], bootstrap_samples, bootstrap_seed),
            "seeds": sorted(values), "pedestrian_count": len(selected),
            "never_updated_count": sum(not row["ever_updated"] for row in selected),
        }
    paired_seeds = sorted(set.intersection(*(set(values) for values in by_p.values())))
    differences = []
    for low_index, low in enumerate(probabilities):
        for high in probabilities[low_index + 1:]:
            differences.append({
                "higher_probability": high, "lower_probability": low,
                "definition": "episode mean at higher probability minus lower probability",
                "seeds": paired_seeds,
                **_mean_interval(
                    [by_p[high][s] - by_p[low][s] for s in paired_seeds],
                    bootstrap_samples, bootstrap_seed,
                ),
            })
    return {"conditions": conditions, "episode_rows": episode_rows,
            "pedestrian_rows": rows, "paired_differences": differences}


def _mixture(
    rows: list[dict[str, Any]], grid: np.ndarray,
) -> list[float] | None:
    """Evaluate the actual Gaussian mixture with episode/pedestrian weighting."""
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_seed[row["env_seed"]].append(row)
    if not by_seed:
        return None
    density = np.zeros_like(grid)
    for selected in by_seed.values():
        means = np.asarray([r["mu_rho"] for r in selected])[:, None]
        variances = np.asarray([r["var_rho"] for r in selected])[:, None]
        components = np.exp(-0.5 * (grid[None, :] - means) ** 2 / variances)
        components /= np.sqrt(2 * np.pi * variances)
        density += components.mean(axis=0) / len(by_seed)
    return density.tolist()


def analyze_belief_runs(
    episodes: Iterable[dict[str, Any]], *, expected_seeds: Iterable[int],
    probabilities: Sequence[float] = (0.0, 0.5, 1.0),
    checkpoints: Sequence[int] = (5, 10, 20), primary_checkpoint: int = 20,
    bootstrap_seed: int = 7301, bootstrap_samples: int = 2000,
) -> dict[str, Any]:
    """Analyze completed episodes without changing source records.

    Rows must include the prior at observation zero and every subsequent observed
    transition for each of the three fixed IDs. Checkpoint snapshots are the rows
    that *performed* the nth measurement update, rather than later prediction-only
    rows carrying the same effective-update counter. Incomplete three-condition
    seeds contribute to available terminal summaries, but never paired checkpoints.
    """
    probabilities = tuple(float(p) for p in probabilities)
    seeds = tuple(sorted(int(s) for s in expected_seeds))
    checkpoints = tuple(sorted(set(int(n) for n in checkpoints)))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected_seeds must be nonempty and unique")
    if not probabilities or len(set(probabilities)) != len(probabilities):
        raise ValueError("probabilities must be nonempty and unique")
    if any(not np.isfinite(p) or p < 0 or p > 1 for p in probabilities):
        raise ValueError("probabilities must be finite and in [0, 1]")
    if primary_checkpoint not in checkpoints or any(n <= 0 for n in checkpoints):
        raise ValueError("positive checkpoints must include primary_checkpoint")
    if bootstrap_samples < 2:
        raise ValueError("bootstrap_samples must be at least two")
    run_index: dict[tuple[int, float], dict[str, Any]] = {}
    histories: dict[tuple[int, float], dict[int, list[dict[str, Any]]]] = {}
    updates: dict[tuple[int, float], dict[int, dict[int, dict[str, Any]]]] = {}
    common_prior: dict[str, float] | None = None
    initial_states: dict[int, Any] = {}
    scenarios: dict[int, Any] = {}
    terminal_rows = []
    for episode in episodes:
        seed, probability = int(episode["env_seed"]), float(episode["prob_to_avoid_robot"])
        key = seed, probability
        if seed not in seeds or probability not in probabilities:
            raise ValueError(f"unexpected seed/probability: {key}")
        if key in run_index:
            raise ValueError(f"duplicate seed/probability: {key}")
        prior = {field: float(episode["prior"][field]) for field in ("mu_rho", "var_rho")}
        if not all(np.isfinite(value) for value in prior.values()) or prior["var_rho"] <= 0:
            raise ValueError("prior must have finite mean and positive variance")
        if common_prior is None:
            common_prior = prior
        elif prior != common_prior:
            raise ValueError("all episodes must use the same prior")
        initial_state = episode["initial_state"]
        if seed in initial_states and initial_states[seed] != initial_state:
            raise ValueError(f"initial-state pairing mismatch for seed {seed}")
        initial_states[seed] = initial_state
        if "scenario" in episode:
            if seed in scenarios and scenarios[seed] != episode["scenario"]:
                raise ValueError(f"scenario/goal pairing mismatch for seed {seed}")
            scenarios[seed] = episode["scenario"]
        by_id: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for source in episode["rows"]:
            row = dict(source)
            pedestrian_id = int(row["pedestrian_id"])
            row["pedestrian_id"] = pedestrian_id
            if any(type(row[field]) is not bool for field in ("measurement_updated", "evidence_available")):
                raise ValueError("measurement_updated and evidence_available must be booleans")
            if row["measurement_updated"] and not row["evidence_available"]:
                raise ValueError("measurement updates require available evidence")
            if any(type(row[field]) is not int or row[field] < 0
                   for field in ("observation_index", "effective_updates")):
                raise ValueError("observation and effective-update counters must be nonnegative integers")
            for field in ("mu_rho", "var_rho", "kappa", "cumulative_information"):
                row[field] = float(row[field])
                if not np.isfinite(row[field]):
                    raise ValueError(f"non-finite {field} for {key}, pedestrian {pedestrian_id}")
            if row["var_rho"] <= 0 or row["kappa"] < 0 or row["cumulative_information"] < 0:
                raise ValueError("variance must be positive and information nonnegative")
            row["sigma_rho"] = float(np.sqrt(row["var_rho"]))
            by_id[pedestrian_id].append(row)
        if len(by_id) != 3:
            raise ValueError("belief separation requires all three fixed pedestrian IDs")
        if "humans" in initial_state:
            initial_ids = [int(human["id"]) for human in initial_state["humans"]]
            if len(initial_ids) != 3 or set(initial_ids) != set(by_id):
                raise ValueError("belief IDs must match the three initial-state humans")
        update_by_id = {}
        for pedestrian_id, history in by_id.items():
            history.sort(key=lambda row: int(row["observation_index"]))
            indices = [int(row["observation_index"]) for row in history]
            if "steps" in episode.get("summary", {}) and len(history) != episode["summary"]["steps"] + 1:
                raise ValueError("each ID must contain summary.steps + 1 observations")
            if indices != list(range(len(indices))):
                raise ValueError("each ID must contain prior and consecutive observation rows")
            initial = history[0]
            if (bool(initial["measurement_updated"]) or int(initial["effective_updates"]) != 0
                    or not np.isclose(initial["mu_rho"], prior["mu_rho"])
                    or not np.isclose(initial["var_rho"], prior["var_rho"])):
                raise ValueError("observation zero must contain the common prior and no update")
            snapshots = {0: initial}
            count = 0
            previous_information = 0.0
            for row in history:
                count += bool(row["measurement_updated"])
                if int(row["effective_updates"]) != count:
                    raise ValueError("effective_updates disagrees with measurement_updated flags")
                if row["cumulative_information"] < previous_information:
                    raise ValueError("cumulative information must not decrease")
                previous_information = row["cumulative_information"]
                if bool(row["measurement_updated"]):
                    snapshots[count] = row
            update_by_id[pedestrian_id] = snapshots
            terminal_rows.append(_snapshot(history[-1], episode, "terminal"))
        if len({len(history) for history in by_id.values()}) != 1:
            raise ValueError("all fixed IDs must be recorded at every observed transition")
        run_index[key], histories[key], updates[key] = episode, by_id, update_by_id
    paired_seeds = [s for s in seeds if all((s, p) in run_index for p in probabilities)]
    for seed in paired_seeds:
        if any(set(histories[seed, p]) != set(histories[seed, probabilities[0]]) for p in probabilities):
            raise ValueError(f"pedestrian-ID pairing mismatch for seed {seed}")
    kwargs = {"bootstrap_samples": bootstrap_samples, "bootstrap_seed": bootstrap_seed}
    terminal = _episode_statistics(terminal_rows, probabilities, **kwargs)
    checkpoint_results = {}
    cohorts: dict[int, dict[int, list[int]]] = {}
    for checkpoint in checkpoints:
        eligible = {
            key: {pedestrian_id for pedestrian_id, snapshots in by_id.items() if checkpoint in snapshots}
            for key, by_id in updates.items()
        }
        cohort = {}
        for seed in paired_seeds:
            ids = sorted(set.intersection(*(eligible[seed, p] for p in probabilities)))
            if ids:
                cohort[seed] = ids
        cohorts[checkpoint] = cohort
        rows = [
            _snapshot(updates[seed, p][pedestrian_id][checkpoint], run_index[seed, p], str(checkpoint))
            for seed, ids in cohort.items() for p in probabilities for pedestrian_id in ids
        ]
        retained_ids = sum(len(ids) for ids in cohort.values())
        per_condition = {}
        for p in probabilities:
            available = [key for key in run_index if key[1] == p]
            reached = sum(len(eligible[key]) for key in available)
            per_condition[_pkey(p)] = {
                "completed_episode_count": len(available),
                "observed_pedestrian_count": 3 * len(available),
                "reached_pedestrian_count": reached,
                "reached_seed_count": sum(bool(eligible[key]) for key in available),
                "fraction_of_observed_pedestrians": reached / (3 * len(available)) if available else None,
                "fraction_of_planned_pedestrians": reached / (3 * len(seeds)),
            }
        checkpoint_results[str(checkpoint)] = {
            **_episode_statistics(rows, probabilities, **kwargs),
            "coverage": {
                "per_condition": per_condition,
                "paired": {
                    "retained_seed_count": len(cohort), "retained_pedestrian_count": retained_ids,
                    "complete_paired_seed_count": len(paired_seeds),
                    "fraction_of_completed_paired_pedestrians": retained_ids / (3 * len(paired_seeds)) if paired_seeds else None,
                    "fraction_of_planned_pedestrians": retained_ids / (3 * len(seeds)),
                    "pedestrian_ids_by_seed": {str(seed): ids for seed, ids in cohort.items()},
                },
            },
        }
    primary_cohort = cohorts[primary_checkpoint]
    curve = {"effective_updates": list(range(primary_checkpoint + 1)), "conditions": {},
             "cohort": checkpoint_results[str(primary_checkpoint)]["coverage"]["paired"]}
    for p in probabilities:
        points = []
        for n in range(primary_checkpoint + 1):
            values = [
                float(np.mean([updates[seed, p][pedestrian_id][n]["mu_rho"] for pedestrian_id in ids]))
                for seed, ids in primary_cohort.items()
            ]
            points.append({"effective_updates": n, **_mean_interval(values, **{
                "samples": bootstrap_samples, "seed": bootstrap_seed,
            })})
        curve["conditions"][_pkey(p)] = points
    distributions = {}
    if common_prior is not None:
        components = terminal_rows + [row for result in checkpoint_results.values() for row in result["pedestrian_rows"]]
        lower = min([common_prior["mu_rho"] - 6 * np.sqrt(common_prior["var_rho"])] +
                    [row["mu_rho"] - 6 * row["sigma_rho"] for row in components])
        upper = max([common_prior["mu_rho"] + 6 * np.sqrt(common_prior["var_rho"])] +
                    [row["mu_rho"] + 6 * row["sigma_rho"] for row in components])
        # A shared base grid is sufficient for broad components. Add local grids
        # only when a narrow component could be missed, deduplicating parameters.
        # This avoids a grid growing by 121 points for every saved pedestrian.
        base_grid = np.linspace(lower, upper, 4097)
        narrow = {(row["mu_rho"], row["sigma_rho"]) for row in components
                  if row["sigma_rho"] < 3 * (upper - lower) / 4096}
        grid = np.unique(np.concatenate([
            base_grid,
            *[np.linspace(mu - 6 * sigma, mu + 6 * sigma, 121) for mu, sigma in sorted(narrow)],
        ]))
        distributions = {"rho": grid.tolist(), "support": "underlying Gaussian on the real line",
                         "prior_density": _mixture([{**common_prior, "env_seed": 0}], grid)}
        for name, section in {"terminal": terminal, **checkpoint_results}.items():
            distributions[name] = {
                _pkey(p): _mixture([row for row in section["pedestrian_rows"] if row["prob_to_avoid_robot"] == p], grid)
                for p in probabilities
            }
    return {
        "schema_version": 1, "probabilities": list(probabilities), "expected_seeds": list(seeds),
        "primary_checkpoint": primary_checkpoint, "prior": common_prior,
        "completion": {
            "complete": len(run_index) == len(seeds) * len(probabilities),
            "completed_episode_count": len(run_index), "expected_episode_count": len(seeds) * len(probabilities),
            "complete_paired_seeds": paired_seeds,
            "missing_runs": [{"env_seed": s, "prob_to_avoid_robot": p} for s in seeds for p in probabilities if (s, p) not in run_index],
        },
        "statistics": {
            "weighting": "Equal pedestrians within each episode, then equal seeds; empty episodes excluded.",
            "interval": "Pointwise 95% percentile bootstrap of episode means over seeds; identical resamples across paired conditions and curve points.",
            "bootstrap_seed": bootstrap_seed, "bootstrap_samples": bootstrap_samples,
            "singleton_interval": "Not estimated with fewer than two seeds.",
            "selection": "Checkpoint cohorts intersect pedestrian IDs across every condition per seed. This post-interaction subset only describes sufficiently observed encounters.",
            "belief_family": "Underlying unbounded Gaussian N(mu_rho,var_rho), not the bounded planning sampling approximation.",
            "condition_semantics": "ORCA avoidance probability is not ground-truth VRC responsiveness.",
        },
        "navigation_outcomes": {
            _pkey(p): {
                "episode_count": sum(key[1] == p for key in run_index),
                **{name: sum(bool(episode.get("summary", {}).get(name, episode.get(name, False)))
                              for key, episode in run_index.items() if key[1] == p)
                   for name in ("success", "collision_any", "timeout", "out_of_map", "runner_limit_reached")},
            } for p in probabilities
        },
        "terminal": terminal, "checkpoints": checkpoint_results,
        "learning_curve": curve, "distributions": distributions,
    }


def aggregate_run(output_dir, *, plots=True):
    from .reporting import save_belief_report

    output = Path(output_dir).expanduser().resolve()
    config = json.loads((output / "run_config.json").read_text())
    snapshot_verified = verify_belief_snapshot(output, config)
    episodes = [json.loads(p.read_text()) for p in sorted(output.glob("avoid*/seed-*/belief.json"))]
    for path in output.glob("avoid*/seed-*/belief.json"):
        record = read_json(path)
        expected_condition = {0.: "avoid00", .5: "avoid05", 1.: "avoid10"}.get(record["prob_to_avoid_robot"])
        if path.parent.name != f"seed-{record['env_seed']}" or path.parent.parent.name != expected_condition:
            raise ExperimentError("Belief file path differs from its seed/condition identity")
    for path in sorted(output.glob("avoid*/seed-*/evaluation.json")):
        saved = read_json(path)
        ep = saved["episode"]
        seed, probability = ep["context"]["env_seed"], saved["prob_to_avoid_robot"]
        _validate_saved_episode(saved, config, seed, probability)
        belief = extract_belief_episode(ep, probability=probability)
        belief["summary"]["runner_limit_reached"] = saved["runner_limit_reached"]
        cached = read_json(path.with_name("belief.json"))
        if any(cached[key] != value for key, value in belief.items()):
            raise ExperimentError("Derived belief data differ from executed observations")
    references = {}
    for episode in episodes:
        seed = episode["env_seed"]
        if seed in references:
            _verify_pair(references[seed], episode)
        else:
            references[seed] = episode
    summary = analyze_belief_runs(
        episodes, expected_seeds=config["environment_seeds"], probabilities=config["probabilities"],
        checkpoints=config["checkpoints"], primary_checkpoint=config["primary_checkpoint"],
        bootstrap_seed=config["bootstrap_seed"], bootstrap_samples=config["bootstrap_samples"],
    )
    summary["source_validation"] = {"complete_source_snapshot_verified": snapshot_verified,
        "raw_evaluation_records_checked": len(list(output.glob("avoid*/seed-*/evaluation.json"))),
        "belief_exports": len(episodes)}
    save_belief_report(summary, output, plots=plots)
    _write_json(output / "encounter_diagnostics.json", [
        {"env_seed": ep["env_seed"], "prob_to_avoid_robot": ep["prob_to_avoid_robot"],
         **ep["encounter_diagnostics"]} for ep in episodes if "encounter_diagnostics" in ep
    ], exclusive=False)
    return summary

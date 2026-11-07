"""Reusable aggregation of per-episode SocNavGym summaries."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping


def aggregate_metrics(summaries: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate one planner's validated per-episode summaries."""

    items = list(summaries)
    count = len(items)

    def count_true(key: str) -> int:
        return sum(bool(item.get(key, False)) for item in items)

    def recorded_event_rate(key: str) -> float | None:
        # Older summaries did not preserve these event flags. Keep their rate
        # unknown rather than interpreting missing observations as non-events.
        if not count or any(not isinstance(item.get(key), bool) for item in items):
            return None
        return count_true(key) / count

    def successful_mean(key: str) -> float | None:
        values = [
            value
            for item in items
            if bool(item.get("success", False))
            and (value := _finite_float(item.get(key))) is not None
        ]
        return sum(values) / len(values) if values else None

    steady_numerator = 0.0
    steady_steps = 0
    for item in items:
        steps = int(item.get("steps", 0))
        steady = item.get("steady_state_decision_latency")
        if isinstance(steady, Mapping):
            latency = _finite_float(steady.get("mean"))
            if latency is not None and steps > 1:
                steady_numerator += latency * (steps - 1)
                steady_steps += steps - 1

    freezing_episodes = sum(int(item.get("freezing_events", 0)) > 0 for item in items)
    return {
        "episodes": count,
        "success_rate": count_true("success") / count if count else None,
        "collision_rate": count_true("collision_any") / count if count else None,
        "timeout_rate": recorded_event_rate("timeout"),
        "out_of_map_rate": recorded_event_rate("out_of_map"),
        "mean_success_time_to_goal": successful_mean("environment_time_to_reach_goal"),
        "mean_success_geometric_path_length": successful_mean("geometric_path_length"),
        "freezing_episode_rate": freezing_episodes / count if count else None,
        "steady_state_decision_latency_weighted_mean_seconds": (
            steady_numerator / steady_steps if steady_steps else None
        ),
    }


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


__all__ = ["aggregate_metrics"]

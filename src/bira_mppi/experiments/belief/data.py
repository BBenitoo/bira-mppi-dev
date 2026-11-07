"""Causal belief extraction and saved-episode validation; no simulation imports."""
import math
from bira_mppi.experiments.navigation.config import protocols

VARIANT_ID = protocols()["table1"]["planners"][-1]
PROBABILITIES = tuple(protocols()["figure4"]["probabilities"])

def extract_belief_episode(episode, *, probability):
    """Export every available posterior, including prior and terminal interval.

    Effective counts advance only on measurement_updated. Non-update rows remain
    in the log because process variance can change even without a measurement.
    The fixed three-person experiment rejects ID changes instead of joining
    disjoint identities or silently dropping their terminal posteriors.
    """
    if episode["planner"] != VARIANT_ID or probability not in PROBABILITIES:
        raise ValueError("unexpected planner or probability")
    if episode["reset_info"]["avoid_probability"] != probability:
        raise ValueError("simulator condition differs from requested probability")
    observation = episode["reset_info"]["responsiveness"]
    model = observation["model"]
    if not model["planning_uses_belief"] or not model["record_diagnostics"]:
        raise ValueError("full online belief planning and evidence recording are required")
    inference = model["config"]
    if inference["update_method"] != "linear_gaussian":
        raise ValueError("original linear_gaussian inference is required")
    initial = observation["initial"]
    frames = episode["planner_trace"]["frames"]
    replay = episode["replay_trace"]["frames"]
    ids = {str(h["id"]) for h in episode["initial_state"]["humans"]}
    if len(ids) != 3 or len(episode["initial_state"]["humans"]) != 3:
        raise ValueError("the experiment requires exactly three stable pedestrian IDs")
    if len(frames) != len(replay) or len(frames) != episode["summary"]["steps"]:
        raise ValueError("traces must include every executed interval, including termination")
    dt = episode["context"]["time_step"]
    snapshots = [initial]
    for index, (frame, state_frame) in enumerate(zip(frames, replay), 1):
        if (frame["step_index"] != index - 1 or state_frame["simulation_step"] != index
                or not math.isclose(frame["simulation_time"], (index - 1) * dt, abs_tol=1e-7)
                or not math.isclose(state_frame["simulation_time"], index * dt, abs_tol=1e-7)):
            raise ValueError("observation/replay indices or times are misaligned")
        humans = state_frame["state"]["humans"]
        if len(humans) != 3 or {str(h["id"]) for h in humans} != ids:
            raise ValueError("pedestrian IDs changed during episode")
        snapshots.append(frame["diagnostics"]["responsiveness"])
    counts = {human_id: 0 for human_id in ids}
    information = dict.fromkeys(ids, 0.0)
    rows = []
    for index, snapshot in enumerate(snapshots):
        if (snapshot["observation_index"] != index or set(snapshot["pedestrians"]) != ids
                or snapshot["update_method"] != "linear_gaussian"):
            raise ValueError("nonconsecutive evidence or misaligned pedestrian IDs")
        for human_id in sorted(ids):
            evidence = snapshot["pedestrians"][human_id]
            mu, sigma, kappa = (float(evidence[k]) for k in ("mu_rho", "sigma_rho", "kappa"))
            updated, available = evidence["measurement_updated"], evidence["evidence_available"]
            if (type(updated) is not bool or type(available) is not bool
                    or str(evidence["pedestrian_id"]) != human_id
                    or not all(math.isfinite(v) for v in (mu, sigma, kappa))
                    or sigma <= 0 or kappa < 0 or (updated and not available)):
                raise ValueError("invalid belief or update evidence")
            if index == 0:
                if (updated or available or kappa != 0
                        or not math.isclose(mu, inference["rho_prior_mean"], abs_tol=1e-6)
                        or not math.isclose(sigma**2, inference["rho_prior_var"], abs_tol=1e-6)):
                    raise ValueError("each episode must start from the identical unupdated prior")
            if updated:
                counts[human_id] += 1
                information[human_id] += kappa
            rows.append({
                "pedestrian_id": evidence["pedestrian_id"], "observation_index": index,
                "simulation_time": index * dt, "mu_rho": mu, "var_rho": sigma**2,
                "sigma_rho": sigma, "kappa": kappa, "measurement_updated": updated,
                "evidence_available": available, "effective_updates": counts[human_id],
                "cumulative_information": information[human_id],
            })
    return {
        "env_seed": episode["context"]["env_seed"], "prob_to_avoid_robot": float(probability),
        "planner_seed": episode["context"]["planner_seed"], "summary": episode["summary"],
        "initial_state": episode["initial_state"],
        "scenario": episode["reset_info"]["staggered_encounters"],
        "prior": {"mu_rho": inference["rho_prior_mean"], "var_rho": inference["rho_prior_var"]},
        "rows": rows,
    }

def encounter_diagnostics(episode, belief):
    """Describe realized geometry and information overlap without filtering data."""
    from collections import Counter
    counts = Counter()
    for row in belief["rows"]:
        counts[row["observation_index"]] += int(row["measurement_updated"])
    active = sum(n > 0 for n in counts.values())
    result = {
        "informative_steps": active,
        "single_pedestrian_informative_steps": sum(n == 1 for n in counts.values()),
        "multiple_pedestrian_informative_steps": sum(n >= 2 for n in counts.values()),
        "fraction_single_given_informative": sum(n == 1 for n in counts.values()) / active if active else None,
        "orca_neighbor_distance": belief["scenario"]["initial_ground_truth"]["orca_parameters"]["orca_neighborDist"],
        "pedestrians": [],
    }
    states = [(0., episode["initial_state"])] + [(frame["simulation_time"], frame["state"])
        for frame in episode["replay_trace"]["frames"]]
    for human in belief["scenario"]["initial_ground_truth"]["humans"]:
        human_id = human["id"]
        distances = []
        for timestamp, state in states:
            position = next(h["position"] for h in state["humans"] if h["id"] == human_id)
            distance = math.dist(position, state["robot_state"][:2])
            distances.append((distance, timestamp))
        nearest, time_at_nearest = min(distances)
        # SocNavGym queries ORCA after advancing the robot, before advancing
        # pedestrians. Use those endpoints to describe neighborhood exposure.
        query_distances = []
        for (_, previous), (timestamp, current) in zip(states, states[1:]):
            position = next(h["position"] for h in previous["humans"] if h["id"] == human_id)
            query_distances.append((math.dist(position, current["robot_state"][:2]), timestamp))
        query_nearest = min(query_distances)[0] if query_distances else None
        radius = result["orca_neighbor_distance"]
        updates = [r for r in belief["rows"] if r["pedestrian_id"] == human_id and r["measurement_updated"]]
        result["pedestrians"].append({
            "pedestrian_id": human_id, "role": human["role"],
            "minimum_center_distance": nearest, "time_at_minimum_distance": time_at_nearest,
            "minimum_distance_at_orca_query": query_nearest,
            "ever_inside_positive_orca_neighbor_distance": (
                query_nearest < radius if query_nearest is not None and radius > 0 else None),
            "effective_updates": len(updates),
            "first_update_time": updates[0]["simulation_time"] if updates else None,
            "last_update_time": updates[-1]["simulation_time"] if updates else None,
        })
    return result

def _verify_pair(reference, candidate):
    for key in ("initial_state", "scenario", "prior"):
        if reference[key] != candidate[key]:
            raise ValueError(f"paired seed {candidate['env_seed']} differs in {key}")

def _validate_saved_episode(saved, config, seed, probability):
    episode = saved["episode"]
    observer = episode["reset_info"]["responsiveness"]["model"]
    context = episode["context"]
    if (saved["prob_to_avoid_robot"] != probability or context["env_seed"] != seed
            or context["planner_seed"] != seed + config["planner_seed_offset"]
            or observer["config"] != config["planner_config"]["responsiveness_inference"]
            or observer["force_params"] != config["robot_force_params"]
            or episode["budget"]["robot_candidate_count"] != config["planner_config"]["robot_candidate_count"]
            or (config["max_steps"] is None and saved["runner_limit_reached"])):
        raise ValueError("saved episode does not match the resolved experiment contract")

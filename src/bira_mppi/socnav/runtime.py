"""Shared device resolution and reproducibility metadata for SocNavGym runs."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
from typing import Any, Mapping

import torch

from bira_mppi.paths import PROJECT_ROOT
from bira_mppi.socnav.adapter import HUMAN_GOAL_REACHED_POLICY
from bira_mppi.socnav.planners import (
    ModeMPPICVPlanner,
    ModeMPPIVRCPlanner,
)
from bira_mppi.core.config import StructuredModeMPPIConfig

REPOSITORY_ROOT = PROJECT_ROOT
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("device must be auto, cpu, or cuda")
    return torch.device(device.type)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def implementation_sha256() -> str:
    module_roots = (PACKAGE_ROOT / "core", PACKAGE_ROOT / "socnav")
    paths = sorted(path for root in module_roots for path in root.rglob("*.py"))
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(PACKAGE_ROOT).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def distribution_commit(distribution: str) -> str | None:
    try:
        direct_url_text = importlib.metadata.distribution(distribution).read_text(
            "direct_url.json"
        )
    except importlib.metadata.PackageNotFoundError:
        return None
    if not direct_url_text:
        return None
    try:
        direct_url = json.loads(direct_url_text)
    except json.JSONDecodeError:
        return None
    commit = direct_url.get("vcs_info", {}).get("commit_id")
    return str(commit) if commit else None


def module_binary_metadata(module_name: str) -> dict[str, str | None]:
    spec = importlib.util.find_spec(module_name)
    if spec is None or spec.origin is None:
        return {"path": None, "sha256": None}
    path = Path(spec.origin).resolve()
    return {
        "path": str(path),
        "sha256": file_sha256(path) if path.is_file() else None,
    }


def git_metadata() -> dict[str, Any]:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"repository_commit": None, "repository_dirty": None}
    return {
        "repository_commit": revision or None,
        "repository_dirty": bool(status),
    }


def planner_config_metadata(
    planner_config: StructuredModeMPPIConfig,
) -> dict[str, Any]:
    mode_config = planner_config.mode_config
    return {
        "horizon": planner_config.horizon,
        "cost_config": asdict(planner_config.cost_config),
        "robot_candidate_count": mode_config.total_samples,
        "mode_names": list(mode_config.mode_names),
        "samples_per_mode": dict(mode_config.mode_sample_counts),
        "refined_mode_count": len(mode_config.modes),
        "mppi_sigma": list(planner_config.mppi_sigma),
        "mppi_lambda": planner_config.mppi_lambda,
        "prediction_chunk_size": planner_config.prediction_chunk_size,
        "extra_clearance": planner_config.extra_clearance,
        "pedestrian_risk": (
            None if planner_config.pedestrian_risk is None
            else asdict(planner_config.pedestrian_risk)
        ),
        "pedestrian_risk_applied_to_mppi": planner_config.experiment_mode != "deterministic_vrc",
        "experiment_mode": planner_config.experiment_mode,
        "uncertainty_seed": planner_config.uncertainty_seed,
        "stochastic_backend": planner_config.stochastic_backend,
        "uncertainty_seed_resolution": "explicit value or per-episode planner_seed; separate Torch generator",
        "responsiveness_inference": (
            None if planner_config.responsiveness_inference is None
            else asdict(planner_config.responsiveness_inference)
        ),
        "predictors": {
            ModeMPPICVPlanner.name: "constant_velocity",
            ModeMPPIVRCPlanner.name: "vrc",
        },
        "mode_parameters": {
            "angular_pulse_amplitude": mode_config.angular_pulse_amplitude,
            "angular_first_center": mode_config.angular_first_center,
            "angular_second_center": mode_config.angular_second_center,
            "angular_first_width": mode_config.angular_first_width,
            "angular_second_width": mode_config.angular_second_width,
            "mode_sample_counts": dict(mode_config.mode_sample_counts),
            **({
                "yield_speed_scale": mode_config.yield_speed_scale,
                "pass_first_speed_increment": mode_config.pass_first_speed_increment,
                "speed_profile_width": mode_config.speed_profile_width,
            } if "yield" in mode_config.mode_names else {}),
        },
    }


RUNTIME_METADATA_FIELDS = (
    "implementation_sha256",
    "repository_commit",
    "repository_dirty",
    "python",
    "platform",
    "torch",
    "torch_cuda_runtime",
    "cudnn",
    "gymnasium",
    "socnavgym",
    "socnavgym_commit",
    "socnavgym_human_goal_policy",
    "numpy",
    "pyrvo2",
    "rvo2_module",
    "device",
    "cuda_device",
)


def collect_runtime_metadata(
    device: str | torch.device,
    *,
    git: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect the same runtime fields for an evaluation and its run contract.

    Formal jobs pass their already-validated Git snapshot; standalone evaluation
    reads the current checkout. Collection does not relax any contract checks.
    """
    device = torch.device(device)
    return {
        "implementation_sha256": implementation_sha256(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gymnasium": package_version("gymnasium"),
        "socnavgym": package_version("socnavgym"),
        "socnavgym_commit": distribution_commit("socnavgym"),
        "socnavgym_human_goal_policy": HUMAN_GOAL_REACHED_POLICY,
        "numpy": package_version("numpy"),
        "pyrvo2": package_version("pyrvo2"),
        "rvo2_module": module_binary_metadata("rvo2"),
        "device": str(device),
        "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        **(git_metadata() if git is None else git),
    }

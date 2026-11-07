"""Configuration helpers independent of individual paper protocols."""
from pathlib import Path
from .artifacts import ExperimentError, read_json


def load_preset(path):
    """Read an explicit experiment preset without importing execution code."""
    config = read_json(path)
    if not isinstance(config, dict):
        raise ExperimentError("Experiment preset must be a JSON object")
    return config


def conditions(config):
    """A comparison has condition subdirectories; an ablation may be one pilot."""
    return config.get("conditions", {".": config})


def algorithm_metadata(metadata):
    """Compare numerical settings from old archives without deleted trace options."""
    obsolete = {"visualization_samples_per_mode", "responsiveness_diagnostics"}
    return {key: value for key, value in metadata.items() if key not in obsolete}

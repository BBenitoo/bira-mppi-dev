"""Atomic artifacts, source snapshots and reproducibility metadata.

Runtime dependencies are imported only when collecting metadata for a new run.
Offline validation reads the saved manifest without importing the simulator.
"""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
from bira_mppi.paths import PROJECT_ROOT


class ExperimentError(ValueError):
    """Missing provenance, changed artifacts, or an inconsistent experiment."""


def read_json(path):
    try:
        return json.loads(Path(path).read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (OSError, ValueError) as exc:
        raise ExperimentError(f"Cannot read {path}: {exc}") from exc


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value, *, exclusive=False):
    """Atomic publication; exclusive mode never replaces a raw artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def run_lock(root):
    """One writer per result directory; stale locks require manual inspection."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".run.lock"
    try:
        with lock.open("x") as stream:
            stream.write(str(os.getpid()) + "\n")
    except FileExistsError as exc:
        raise ExperimentError(f"Run is locked: {lock}") from exc
    try:
        yield
    finally:
        lock.unlink()


def verify_snapshot(root, config):
    expected = dict(config["source"]["files_sha256"])
    expected["pilot/environment.json"] = config["environment"]["config_sha256"]
    actual = {}
    try:
        with tarfile.open(Path(root) / "snapshot.tar") as archive:
            for member in archive:
                if not member.isfile() or member.name in actual:
                    raise ExperimentError("Duplicate or non-file snapshot member")
                actual[member.name] = hashlib.sha256(archive.extractfile(member).read()).hexdigest()
    except (OSError, tarfile.TarError) as exc:
        raise ExperimentError(f"Missing or invalid source snapshot: {root}") from exc
    if actual != expected:
        raise ExperimentError("Source snapshot hashes differ from run_config.json")


def verify_belief_snapshot(root, config):
    """New Fig. 4 archives cover the complete source manifest; old exports may not."""
    if "source" not in config or "files_sha256" not in config["source"]:
        return False
    actual = {}
    try:
        with tarfile.open(Path(root) / "source_snapshot.tar.gz") as archive:
            for member in archive:
                if not member.isfile() or member.name in actual:
                    raise ExperimentError("Invalid belief source snapshot member")
                actual[member.name] = hashlib.sha256(archive.extractfile(member).read()).hexdigest()
    except (OSError, tarfile.TarError) as exc:
        raise ExperimentError("Missing or invalid belief source snapshot") from exc
    if actual != config["source"]["files_sha256"]:
        raise ExperimentError("Belief source snapshot differs from saved manifest")
    return True


def source_files():
    paths = list((PROJECT_ROOT / "src" / "bira_mppi").rglob("*.py"))
    paths += [PROJECT_ROOT / "pyproject.toml", PROJECT_ROOT / "environment.yml"]
    for suffix in ("*.json", "*.yaml"):
        paths.extend((PROJECT_ROOT / "src/bira_mppi/experiments").rglob(suffix))
    return {p.relative_to(PROJECT_ROOT).as_posix(): p for p in sorted(paths)}


def collect_provenance(device):
    from bira_mppi.socnav import runtime
    metadata = runtime.collect_runtime_metadata(runtime.resolve_device(device))
    return {"source": {**runtime.git_metadata(), "files_sha256": {n: sha256(p) for n, p in source_files().items()}},
            "runtime": metadata}


def snapshot(root, config):
    root = Path(root)
    path = root / "snapshot.tar"
    if not path.exists():
        fd, name = tempfile.mkstemp(prefix=".snapshot-", dir=root)
        os.close(fd)
        try:
            with tarfile.open(name, "w") as archive:
                for key, p in source_files().items():
                    archive.add(p, arcname=key, recursive=False)
                data = json_bytes(config["resolved_environment"])
                member = tarfile.TarInfo("pilot/environment.json")
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
            os.link(name, path)
        finally:
            Path(name).unlink(missing_ok=True)
    verify_snapshot(root, config)

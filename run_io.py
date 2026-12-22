"""Run manifests and crash-safe checkpoint publication."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, data: dict) -> None:
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def new_run() -> Path:
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RUNS / f"{tag}-{uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def publish_checkpoint(model, directory: Path) -> Path:
    path = directory / f"ppo_{model.num_timesteps:012d}.zip"
    if not path.exists():
        temp = directory / f".{path.stem}.{uuid4().hex}.zip"
        try:
            model.save(temp)
            with ZipFile(temp) as archive:
                if archive.testzip() is not None or "policy.pth" not in archive.namelist():
                    raise OSError("SB3 checkpoint ZIP failed integrity validation")
            with temp.open("r+b") as stream:
                os.fsync(stream.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    write_json(directory / "latest.json", {
        "checkpoint": path.name, "timesteps": model.num_timesteps, "saved_utc": timestamp(),
    })
    return path


def load_contract(checkpoint: str | Path, schema: str, action_repeat: int | None = None) -> tuple[Path, dict]:
    # Accept a run folder, its atomic pointer, or one of its numbered checkpoints.
    path = Path(checkpoint).resolve(strict=True)
    if not path.is_relative_to(RUNS.resolve()):
        raise ValueError("Checkpoints must be under this project's runs/ directory.")
    if path.is_dir():
        path = path / "latest.json"
    if path.name == "latest.json":
        name = json.loads(path.read_text(encoding="utf-8"))["checkpoint"]
        if Path(name).name != name:
            raise ValueError("Invalid checkpoint filename in latest.json.")
        path = path.with_name(name)
    path = path.resolve(strict=True)
    if not path.is_relative_to(RUNS.resolve()) or not path.is_file() or path.suffix != ".zip":
        raise ValueError("Expected a numbered SB3 ZIP from this project.")
    manifest = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
    if manifest.get("policy_schema") != schema:
        raise ValueError(f"Incompatible observation or action schema: {path}")
    if action_repeat is not None and manifest["arena"]["action_repeat"] != action_repeat:
        raise ValueError(f"Checkpoint action repeat differs from the requested arena: {path}")
    return path, manifest

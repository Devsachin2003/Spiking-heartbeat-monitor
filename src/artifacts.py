"""Read and write experiment provenance."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_config_digest(path):
    """Hash the frozen configuration using the original Windows line endings."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest()


def matches_historical_hash(path, expected):
    """Accept historical text saved with either Git checkout line-ending convention."""
    if digest(path) == expected:
        return True
    if path.suffix not in {".py", ".json", ".csv", ".log", ".md"}:
        return False
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    return any(hashlib.sha256(content).hexdigest() == expected for content in (lf, crlf))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_checkpoint(path, checkpoint):
    """Atomically publish a checkpoint in its output directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary_path = Path(handle.name)

    try:
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)

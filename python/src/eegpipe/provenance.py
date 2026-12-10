"""Provenance: code hashes, package versions, a manifest of every output file."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from importlib import metadata
from pathlib import Path

PACKAGES = ["eegpipe", "mne", "mne-icalabel", "python-picard", "mne-connectivity", "fooof", "specparam", "numpy",
            "scipy", "pandas"]


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def code_hashes(package_dir: str | Path | None = None) -> dict:
    """SHA-256 of every .py file of the installed eegpipe package: freeze these before processing real data."""
    d = Path(package_dir) if package_dir else Path(__file__).parent
    return {p.name: sha256(p) for p in sorted(d.glob("*.py"))}


def write_manifest(outdir: str | Path, extra: dict | None = None) -> Path:
    """manifest.json: time, versions, code hashes and SHA-256 + size of every file under outdir."""
    out = Path(outdir)
    files = {str(p.relative_to(out)): dict(sha256=sha256(p), bytes=p.stat().st_size)
             for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    m = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), versions=versions(), code_sha256=code_hashes(), files=files)
    if extra:
        m.update(extra)
    p = out / "manifest.json"
    p.write_text(json.dumps(m, indent=2, default=str), encoding="utf-8")
    return p


def verify_manifest(outdir: str | Path) -> list[str]:
    """Return the files whose hash no longer matches (empty list = unchanged)."""
    out = Path(outdir)
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    return [f for f, v in m["files"].items() if not (out / f).exists() or sha256(out / f) != v["sha256"]]

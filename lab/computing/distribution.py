"""Explicit, reviewable deployment inventory; licenses are not extension-filtered."""

import hashlib
import zipfile
from pathlib import Path, PurePosixPath

from .storage import hash_file, read_json


def distribution_files(root):
    root = Path(root).resolve()
    inventory = read_json(root / "provenance/DEPLOYMENT_INVENTORY.json")
    if inventory.get("schema") != "trioctagon-deployment-inventory/1":
        raise ValueError("Unknown deployment inventory.")
    names = inventory["files"]
    if not isinstance(names, list) or len(names) != len(set(names)):
        raise ValueError("Invalid deployment inventory membership.")
    files = {}
    for name in names:
        p = PurePosixPath(name)
        target = (root / name).resolve()
        if (
            p.is_absolute()
            or ".." in p.parts
            or "\\" in name
            or ":" in name
            or not target.is_relative_to(root)
        ):
            raise ValueError("Unsafe deployment member.")
        if not target.is_file():
            raise ValueError("Required deployment member missing: " + name)
        files[name] = target.read_bytes()
    required = [
        "legacy/authorities/native/LICENSE",
        "LICENSING_AND_ATTRIBUTION.md",
        "provenance/DEPLOYMENT_INVENTORY.json",
    ]
    if any(name not in files for name in required):
        raise ValueError("Deployment inventory omits mandatory licenses or inventory.")
    return files


def verify_deployment(path, source_root=None):
    """Read the finished ZIP independently; verify exact membership and required notices."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or z.testzip() is not None:
            raise ValueError("Duplicate/damaged deployment members.")
        for name in names:
            p = PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
                raise ValueError("Unsafe deployment member.")
        rows = [
            line.split("  ", 1)
            for line in z.read("MANIFEST.sha256").decode().splitlines()
        ]
        if len(rows) != len(names) - 1 or set(names) != {n for h, n in rows} | {
            "MANIFEST.sha256"
        }:
            raise ValueError("Deployment manifest membership differs.")
        for h, name in rows:
            if hashlib.sha256(z.read(name)).hexdigest() != h:
                raise ValueError("Deployment member hash differs: " + name)
        import json

        inventory = json.loads(z.read("provenance/DEPLOYMENT_INVENTORY.json"))
        if set(names) != set(inventory["files"]) | {
            "model.json",
            "DEPLOYMENT.md",
            "MANIFEST.sha256",
        }:
            raise ValueError("Deployment differs from explicit distribution inventory.")
        if "legacy/authorities/native/LICENSE" not in names:
            raise ValueError("Apache license missing.")
        if source_root:
            for name, data in distribution_files(source_root).items():
                if z.read(name) != data:
                    raise ValueError("Deployment differs from reviewed source: " + name)
    return dict(passed=True, files=len(names), sha256=hash_file(path))

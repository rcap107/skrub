"""doc/version.json rotation and validation helpers."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Literal

from .version import next_dev_version, parse_version

DOCS_BASE_URL = "https://skrub-data.org"
DEFAULT_MAX_ARCHIVED = 5


def load_version_json(path: Path) -> list[dict[str, Any]]:
    """Load ``doc/version.json`` from disk."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("doc/version.json must contain a JSON array")
    return data


def dump_version_json(data: list[dict[str, Any]]) -> str:
    """Serialize ``doc/version.json`` with 4-space indentation and trailing newline."""
    return json.dumps(data, indent=4) + "\n"


def write_version_json(path: Path, data: list[dict[str, Any]]) -> None:
    """Write ``doc/version.json`` to disk."""
    path.write_text(dump_version_json(data), encoding="utf-8")


def rotate_version_json(
    data: list[dict[str, Any]],
    version: str,
    kind: Literal["minor", "patch"],
    *,
    max_archived: int = DEFAULT_MAX_ARCHIVED,
) -> list[dict[str, Any]]:
    """Rotate ``doc/version.json`` for a post-release PR.

    - ``minor``: bumps ``dev`` to ``next_dev_version(version)``, sets ``stable``
      to ``version``, moves the previous ``stable`` entry into the archive with
      URL ``/MAJOR.MINOR/``, preserves existing archived entries untouched, and
      caps the archived list to ``max_archived`` entries.
    - ``patch``: updates only the ``stable`` entry (``name`` and ``version``);
      leaves ``dev`` and archived entries untouched.
    """
    if max_archived < 0:
        raise ValueError(f"max_archived must be >= 0, got {max_archived}")
    if len(data) < 2:
        raise ValueError(
            "doc/version.json must have at least 'dev' and 'stable' entries"
        )

    parsed_new = parse_version(version)
    if not parsed_new.is_final:
        raise ValueError(
            f"doc/version.json rotation requires a final release (X.Y.Z), "
            f"got {version!r}"
        )

    entries = copy.deepcopy(data)
    old_dev = entries[0]
    old_stable = entries[1]
    existing_archived = entries[2:]

    if old_stable.get("version") == version:
        raise ValueError(
            f"doc/version.json stable entry is already {version!r}; "
            "rotation appears to be already applied."
        )

    old_stable_ver = str(old_stable["version"])
    old_stable_parsed = parse_version(old_stable_ver, allow_short=True)

    if kind == "patch":
        if old_stable_parsed.major_minor_tuple != parsed_new.major_minor_tuple:
            raise ValueError(
                f"Patch rotation for {version!r} expects stable entry in series "
                f"{parsed_new.major_minor!r}, got {old_stable_ver!r}"
            )
        if (
            old_stable_parsed.patch is not None
            and parsed_new.patch is not None
            and parsed_new.patch <= old_stable_parsed.patch
        ):
            raise ValueError(
                f"Patch version {version!r} must be newer than current stable "
                f"{old_stable_ver!r}"
            )
        new_stable = copy.deepcopy(old_stable)
        new_stable["name"] = f"{version} (stable)"
        new_stable["version"] = version
        new_stable["url"] = f"{DOCS_BASE_URL}/stable/"
        new_stable["preferred"] = True
        return [old_dev, new_stable, *existing_archived]

    if kind == "minor":
        if parsed_new.major_minor_tuple <= old_stable_parsed.major_minor_tuple:
            raise ValueError(
                f"Minor version {version!r} must be newer than current stable "
                f"{old_stable_ver!r}"
            )
        new_dev_ver = next_dev_version(version)
        new_dev = {
            "name": f"{new_dev_ver} (dev)",
            "version": new_dev_ver,
            "url": f"{DOCS_BASE_URL}/dev/",
        }
        new_stable = {
            "name": f"{version} (stable)",
            "version": version,
            "url": f"{DOCS_BASE_URL}/stable/",
            "preferred": True,
        }
        archived_prev = {
            "name": old_stable_ver,
            "version": old_stable_ver,
            "url": f"{DOCS_BASE_URL}/{old_stable_parsed.major_minor}/",
        }
        archived = [archived_prev, *existing_archived][:max_archived]
        return [new_dev, new_stable, *archived]

    raise ValueError(f"Unknown release kind: {kind!r}")


def check_version_json(
    data: Any,
    version: str,
    kind: Literal["minor", "patch"],
    stage: Literal["pre", "release", "post"],
    *,
    max_archived: int = DEFAULT_MAX_ARCHIVED,
) -> list[str]:
    """Validate ``doc/version.json`` and return a list of error messages."""
    errors: list[str] = []

    if not isinstance(data, list) or len(data) < 2:
        return [
            "doc/version.json must be a JSON array with at least dev and stable entries"
        ]

    for idx, entry in enumerate(data):
        if not isinstance(entry, dict):
            errors.append(f"doc/version.json[{idx}] must be an object")
            continue
        for key in ("name", "version", "url"):
            if not isinstance(entry.get(key), str) or not entry[key]:
                errors.append(
                    f"doc/version.json[{idx}] is missing a non-empty string {key!r}"
                )
    if errors:
        return errors

    preferred_indices = [i for i, e in enumerate(data) if e.get("preferred") is True]
    if preferred_indices != [1]:
        errors.append(
            "doc/version.json must have 'preferred': true on exactly the stable "
            f"entry (index 1); found at indices {preferred_indices}"
        )

    dev_entry, stable_entry = data[0], data[1]

    # Validate dev entry
    try:
        dev_parsed = parse_version(dev_entry["version"])
        if not dev_parsed.is_dev:
            errors.append(
                f"doc/version.json[0] must be a dev version, got "
                f"{dev_entry['version']!r}"
            )
    except ValueError as exc:
        errors.append(f"doc/version.json[0]: {exc}")
        dev_parsed = None

    if dev_entry["url"] != f"{DOCS_BASE_URL}/dev/":
        errors.append(
            f"doc/version.json[0] url must be {DOCS_BASE_URL + '/dev/'!r}, "
            f"got {dev_entry['url']!r}"
        )
    if dev_entry["name"] != f"{dev_entry['version']} (dev)":
        errors.append(
            f"doc/version.json[0] name must be {dev_entry['version'] + ' (dev)'!r}, "
            f"got {dev_entry['name']!r}"
        )

    # Validate stable entry
    try:
        stable_parsed = parse_version(stable_entry["version"])
        if not stable_parsed.is_final:
            errors.append(
                f"doc/version.json[1] must be a final release version (X.Y.Z), "
                f"got {stable_entry['version']!r}"
            )
    except ValueError as exc:
        errors.append(f"doc/version.json[1]: {exc}")
        stable_parsed = None

    if stable_entry["url"] != f"{DOCS_BASE_URL}/stable/":
        errors.append(
            f"doc/version.json[1] url must be {DOCS_BASE_URL + '/stable/'!r}, "
            f"got {stable_entry['url']!r}"
        )
    if stable_entry["name"] != f"{stable_entry['version']} (stable)":
        errors.append(
            f"doc/version.json[1] name must be "
            f"{stable_entry['version'] + ' (stable)'!r}, "
            f"got {stable_entry['name']!r}"
        )

    if (
        dev_parsed is not None
        and stable_parsed is not None
        and dev_parsed.major_minor_tuple <= stable_parsed.major_minor_tuple
    ):
        errors.append(
            f"doc/version.json dev version ({dev_parsed.raw}) must be newer than "
            f"stable version ({stable_parsed.raw})"
        )

    # Validate archived entries
    archived = data[2:]
    prev_mm = stable_parsed.major_minor_tuple if stable_parsed is not None else None
    seen_mm: set[tuple[int, int]] = set()
    if stable_parsed is not None:
        seen_mm.add(stable_parsed.major_minor_tuple)

    for offset, entry in enumerate(archived, start=2):
        try:
            arch_parsed = parse_version(entry["version"], allow_short=True)
        except ValueError as exc:
            errors.append(f"doc/version.json[{offset}]: {exc}")
            continue
        if arch_parsed.is_dev:
            errors.append(
                f"doc/version.json[{offset}] archived entry cannot be a dev version: "
                f"{entry['version']!r}"
            )
        expected_url = f"{DOCS_BASE_URL}/{arch_parsed.major_minor}/"
        if entry["url"] != expected_url:
            errors.append(
                f"doc/version.json[{offset}] url must be {expected_url!r}, "
                f"got {entry['url']!r}"
            )
        mm = arch_parsed.major_minor_tuple
        if mm in seen_mm:
            errors.append(
                f"doc/version.json[{offset}] duplicates minor series "
                f"{arch_parsed.major_minor!r}"
            )
        seen_mm.add(mm)
        if prev_mm is not None and mm >= prev_mm:
            errors.append(
                f"doc/version.json[{offset}] ({entry['version']}) is not strictly "
                f"older than the preceding entry"
            )
        prev_mm = mm

    # Stage-specific checks
    target_parsed = parse_version(version)
    if stage in ("pre", "release"):
        if stable_entry["version"] == version:
            errors.append(
                f"doc/version.json stable entry is already {version!r} in stage "
                f"{stage!r} (version.json is rotated in the post-release PR)"
            )
    elif stage == "post":
        if stable_entry["version"] != version:
            errors.append(
                f"doc/version.json stable entry must be {version!r} in stage 'post', "
                f"got {stable_entry['version']!r}"
            )
        if kind == "minor":
            expected_dev = next_dev_version(version)
            if dev_entry["version"] != expected_dev:
                errors.append(
                    f"doc/version.json dev entry must be {expected_dev!r} after "
                    f"minor release {version!r}, got {dev_entry['version']!r}"
                )
            if len(archived) > max_archived:
                errors.append(
                    f"doc/version.json has {len(archived)} archived entries, "
                    f"exceeding max_archived={max_archived}"
                )
        elif kind == "patch":
            if (
                dev_parsed is not None
                and dev_parsed.major_minor_tuple <= target_parsed.major_minor_tuple
            ):
                errors.append(
                    f"doc/version.json dev entry ({dev_parsed.raw}) must remain newer "
                    f"than patch release {version!r}"
                )
    else:
        raise ValueError(f"Unknown stage: {stage!r}")

    return errors

"""Stage-aware release invariant checks and patch breaking-change guards."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .changelog import (
    ONGOING_HEADER,
    extract_bullets,
    find_release_headers,
    has_ongoing_header,
    has_version_header,
    parse_subsections,
    release_section,
)
from .version import (
    expected_pre_versions,
    next_dev_version,
    parse_version,
    read_version,
    release_kind,
)
from .version_json import DEFAULT_MAX_ARCHIVED, check_version_json, load_version_json

Stage = Literal["pre", "release", "post"]

# Patterns checked across ALL subsections (including Bugfixes) for patch releases.
_ALL_SUBSECTIONS_BREAKING_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("deprecated", re.compile(r"\bdeprecat(?:ed|es|e|ion)\b", re.IGNORECASE)),
    ("removed", re.compile(r"\bremoved\b", re.IGNORECASE)),
    ("renamed", re.compile(r"\brenamed\b", re.IGNORECASE)),
    (
        "backwards incompatible",
        re.compile(r"\bbackwards?[- ]incompatible\b", re.IGNORECASE),
    ),
    ("no longer supported", re.compile(r"\bno\s+longer\s+supported\b", re.IGNORECASE)),
)

# Bare "no longer" is very common in Bugfixes ("no longer fails/raises/ignores"),
# so it is only checked outside Bugfixes.
_NON_BUGFIX_BREAKING_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("no longer", re.compile(r"\bno\s+longer\b", re.IGNORECASE)),
)


@dataclass(frozen=True)
class Finding:
    """A single validation error or warning."""

    severity: Literal["error", "warning"]
    message: str


def _preview(bullet: str, max_len: int = 80) -> str:
    collapsed = " ".join(bullet.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3] + "..."


def check_patch_changelog(section_rst: str, version: str) -> list[Finding]:
    """Validate that a patch release changelog section obeys the no-breaking policy."""
    findings: list[Finding] = []
    subsections = parse_subsections(section_rst)

    deprecations = subsections.get("Deprecations", "").strip()
    if deprecations:
        findings.append(
            Finding(
                "error",
                f"Patch release {version} has non-empty 'Deprecations' section in "
                "CHANGES.rst. Patches must not contain breaking changes or "
                "deprecations: release a minor version instead, or backport only "
                "non-breaking fixes.",
            )
        )

    new_features = subsections.get("New Features", "").strip()
    if new_features:
        findings.append(
            Finding(
                "warning",
                f"Patch release {version} has entries under 'New Features' "
                "(non-breaking additions are allowed by policy; confirm intended).",
            )
        )

    for sub_name, body in subsections.items():
        if sub_name == "Deprecations" or not body.strip():
            continue
        patterns = list(_ALL_SUBSECTIONS_BREAKING_PATTERNS)
        if sub_name != "Bugfixes":
            patterns.extend(_NON_BUGFIX_BREAKING_PATTERNS)

        for bullet in extract_bullets(body):
            # Collapse whitespace so phrases wrapped across lines still match.
            normalized = " ".join(bullet.split())
            matched_labels: list[str] = []
            for label, pattern in patterns:
                if pattern.search(normalized):
                    # Avoid redundant "no longer" if "no longer supported" matched.
                    if label == "no longer" and "no longer supported" in matched_labels:
                        continue
                    matched_labels.append(label)
            if matched_labels:
                joined = ", ".join(repr(lbl) for lbl in matched_labels)
                findings.append(
                    Finding(
                        "warning",
                        f"Patch release {version} [{sub_name}] contains "
                        f"breaking-change wording ({joined}): {_preview(bullet)}",
                    )
                )

    return findings


def _check_git_clean(repo_root: Path) -> Finding | None:
    if not (repo_root / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return Finding("error", f"Failed to run 'git status': {proc.stderr.strip()}")
    if proc.stdout.strip():
        return Finding(
            "error",
            "Working tree is dirty (commit/stash changes or pass --allow-dirty).",
        )
    return None


def _check_on_tag(repo_root: Path, version: str) -> list[Finding]:
    if not (repo_root / ".git").exists():
        return [Finding("error", "--on-tag requires a git checkout")]
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    tag = subprocess.run(
        ["git", "rev-parse", f"refs/tags/{version}^{{commit}}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if head.returncode != 0:
        return [Finding("error", f"Failed to resolve HEAD: {head.stderr.strip()}")]
    if tag.returncode != 0:
        return [Finding("error", f"Git tag {version!r} does not exist locally")]
    if head.stdout.strip() != tag.stdout.strip():
        return [
            Finding(
                "error",
                f"HEAD ({head.stdout.strip()[:10]}) does not match tag "
                f"{version!r} ({tag.stdout.strip()[:10]})",
            )
        ]
    return []


def check_release_state(
    repo_root: Path,
    version: str,
    stage: Stage,
    *,
    check_clean: bool = True,
    on_tag: bool = False,
    max_archived: int = DEFAULT_MAX_ARCHIVED,
) -> list[Finding]:
    """Run all Step 1 release invariants for ``version`` at ``stage``."""
    findings: list[Finding] = []

    try:
        parsed_target = parse_version(version)
        kind = release_kind(version)
    except ValueError as exc:
        return [Finding("error", str(exc))]

    if stage not in ("pre", "release", "post"):
        return [Finding("error", f"Invalid stage: {stage!r}")]

    if check_clean:
        dirty = _check_git_clean(repo_root)
        if dirty is not None:
            findings.append(dirty)

    if on_tag:
        if stage != "release":
            findings.append(
                Finding("error", "--on-tag is only valid with --stage release")
            )
        else:
            findings.extend(_check_on_tag(repo_root, version))

    version_file = repo_root / "skrub" / "VERSION.txt"
    changes_file = repo_root / "CHANGES.rst"
    version_json_file = repo_root / "doc" / "version.json"

    for required in (version_file, changes_file, version_json_file):
        if not required.is_file():
            findings.append(Finding("error", f"Required file missing: {required}"))
    if any(
        f.severity == "error" and "Required file missing" in f.message for f in findings
    ):
        return findings

    # 1. skrub/VERSION.txt checks
    current_version = read_version(version_file)
    try:
        parsed_current = parse_version(current_version)
    except ValueError as exc:
        findings.append(Finding("error", f"skrub/VERSION.txt: {exc}"))
        parsed_current = None

    if stage == "pre":
        allowed = expected_pre_versions(version)
        if current_version not in allowed:
            allowed_str = " or ".join(repr(v) for v in allowed)
            findings.append(
                Finding(
                    "error",
                    f"skrub/VERSION.txt is {current_version!r}, expected "
                    f"{allowed_str} before preparing {version!r}",
                )
            )
    elif stage == "release":
        if current_version != version:
            findings.append(
                Finding(
                    "error",
                    f"skrub/VERSION.txt is {current_version!r}, expected {version!r}",
                )
            )
    elif stage == "post":
        if kind == "minor":
            expected_dev = next_dev_version(version)
            if current_version != expected_dev:
                findings.append(
                    Finding(
                        "error",
                        f"skrub/VERSION.txt is {current_version!r}, expected "
                        f"{expected_dev!r} after minor release {version!r}",
                    )
                )
        else:
            if parsed_current is None or not parsed_current.is_dev:
                findings.append(
                    Finding(
                        "error",
                        f"skrub/VERSION.txt must remain a .dev version on main "
                        f"after patch release {version!r}, got {current_version!r}",
                    )
                )
            elif parsed_current.major_minor_tuple <= parsed_target.major_minor_tuple:
                findings.append(
                    Finding(
                        "error",
                        f"skrub/VERSION.txt ({current_version!r}) must be newer than "
                        f"patch release {version!r}",
                    )
                )

    # 2. CHANGES.rst checks
    changes_text = changes_file.read_text(encoding="utf-8")
    has_ongoing = has_ongoing_header(changes_text)
    has_ver = has_version_header(changes_text, version)

    if stage == "pre":
        if not has_ongoing:
            findings.append(
                Finding(
                    "error",
                    f"CHANGES.rst is missing the {ONGOING_HEADER!r} header",
                )
            )
        if has_ver:
            findings.append(
                Finding(
                    "error",
                    f"CHANGES.rst already contains a header for {version!r}",
                )
            )
        if has_ongoing:
            sec = release_section(changes_text, None)
            subsections = parse_subsections(sec)
            if not any(body.strip() for body in subsections.values()):
                findings.append(
                    Finding(
                        "warning",
                        f"CHANGES.rst {ONGOING_HEADER!r} section has no entries",
                    )
                )
            if kind == "patch":
                findings.extend(check_patch_changelog(sec, version))

    elif stage == "release":
        if has_ongoing:
            findings.append(
                Finding(
                    "error",
                    f"CHANGES.rst must not contain {ONGOING_HEADER!r} in a release",
                )
            )
        if not has_ver:
            findings.append(
                Finding(
                    "error",
                    f"CHANGES.rst is missing a header for {version!r}",
                )
            )
        else:
            sec = release_section(changes_text, version)
            if kind == "patch":
                findings.extend(check_patch_changelog(sec, version))

    elif stage == "post":
        if not has_ongoing:
            findings.append(
                Finding(
                    "error",
                    f"CHANGES.rst must contain {ONGOING_HEADER!r} after post-release",
                )
            )
        if not has_ver:
            findings.append(
                Finding(
                    "error",
                    f"CHANGES.rst must contain {version!r} after post-release",
                )
            )
        if has_ongoing and has_ver:
            headers = find_release_headers(changes_text)
            if (
                len(headers) < 2
                or headers[0].version is not None
                or headers[1].version != version
            ):
                findings.append(
                    Finding(
                        "error",
                        f"CHANGES.rst must have {ONGOING_HEADER!r} immediately above "
                        f"{version!r} after post-release",
                    )
                )
            ongoing_sec = release_section(changes_text, None)
            if any(body.strip() for body in parse_subsections(ongoing_sec).values()):
                findings.append(
                    Finding(
                        "warning",
                        f"CHANGES.rst {ONGOING_HEADER!r} section is not empty "
                        "(confirm whether new entries were intentionally added)",
                    )
                )

    # 3. doc/version.json checks
    try:
        vj_data = load_version_json(version_json_file)
    except (json.JSONDecodeError, ValueError) as exc:
        findings.append(Finding("error", f"doc/version.json is invalid: {exc}"))
    else:
        for msg in check_version_json(
            vj_data,
            version,
            kind,
            stage,
            max_archived=max_archived,
        ):
            findings.append(Finding("error", msg))
        if stage == "post" and isinstance(vj_data, list) and vj_data:
            dev_ver = vj_data[0].get("version")
            if dev_ver != current_version:
                findings.append(
                    Finding(
                        "error",
                        f"doc/version.json dev version ({dev_ver!r}) does not match "
                        f"skrub/VERSION.txt ({current_version!r})",
                    )
                )

    return findings

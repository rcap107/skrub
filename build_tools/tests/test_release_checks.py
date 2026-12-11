"""Tests for build_tools._release.checks."""

import shutil
import subprocess
from pathlib import Path

import pytest

from build_tools._release.changelog import (
    prepare_post_changelog,
    rename_ongoing_header,
)
from build_tools._release.checks import check_patch_changelog, check_release_state
from build_tools._release.version import write_version
from build_tools._release.version_json import (
    load_version_json,
    rotate_version_json,
    write_version_json,
)

FIXTURES = Path(__file__).parent / "fixtures"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_repo(tmp_path: Path) -> Path:
    (tmp_path / "skrub").mkdir()
    (tmp_path / "doc").mkdir()
    write_version(tmp_path / "skrub" / "VERSION.txt", "0.13.dev0")
    shutil.copyfile(FIXTURES / "changes_sample.txt", tmp_path / "CHANGES.rst")
    shutil.copyfile(
        FIXTURES / "version_json_sample.json",
        tmp_path / "doc" / "version.json",
    )
    return tmp_path


def test_check_release_state_full_minor_lifecycle(tmp_path: Path):
    repo = _make_repo(tmp_path)

    # Stage 1: pre
    assert check_release_state(repo, "0.13.0", "pre", check_clean=False) == []

    # Stage 2: release (VERSION.txt + CHANGES.rst updated; version.json untouched)
    write_version(repo / "skrub" / "VERSION.txt", "0.13.0")
    changes = (repo / "CHANGES.rst").read_text(encoding="utf-8")
    (repo / "CHANGES.rst").write_text(
        rename_ongoing_header(changes, "0.13.0"), encoding="utf-8"
    )
    assert check_release_state(repo, "0.13.0", "release", check_clean=False) == []

    # Stage 3: post (on main)
    write_version(repo / "skrub" / "VERSION.txt", "0.14.dev0")
    (repo / "CHANGES.rst").write_text(
        prepare_post_changelog(changes, "0.13.0"), encoding="utf-8"
    )
    vj = load_version_json(repo / "doc" / "version.json")
    write_version_json(
        repo / "doc" / "version.json", rotate_version_json(vj, "0.13.0", "minor")
    )
    assert check_release_state(repo, "0.13.0", "post", check_clean=False) == []


def test_check_release_state_negative_cases(tmp_path: Path):
    repo = _make_repo(tmp_path)

    # Running stage=release on pre state fails VERSION.txt and CHANGES.rst checks.
    findings = check_release_state(repo, "0.13.0", "release", check_clean=False)
    errors = [f.message for f in findings if f.severity == "error"]
    assert any("VERSION.txt" in m for m in errors)
    assert any("Ongoing Development" in m for m in errors)
    assert any("missing a header for '0.13.0'" in m for m in errors)

    # Invalid version string.
    bad = check_release_state(repo, "v0.13.0", "pre", check_clean=False)
    assert len(bad) == 1 and bad[0].severity == "error"


def test_patch_breaking_change_guard():
    # Bugfix with "no longer fails" must NOT warn, while "deprecated" MUST warn.
    clean_patch = """\
New Features
------------

Changes
-------
- Improved error message for invalid inputs.

Bugfixes
--------
- :class:`TableReport` no longer fails on ``float16`` columns.
- :class:`SessionEncoder` no longer ignores sub-second gaps.

Deprecations
------------
"""
    assert check_patch_changelog(clean_patch, "0.12.1") == []

    # Deprecations section -> error; New Features -> warning;
    # deprecated in Bugfixes -> warning; line-wrapped "no longer supported" -> warning;
    # bare "no longer" in Changes -> warning.
    risky_patch = """\
New Features
------------
- Added :class:`FancyEncoder`.

Changes
-------
- Explicit ``None`` values are no longer treated as "leave unchanged".
- Support for Python 3.10 is no
  longer supported.

Bugfixes
--------
- Fixed warning for deprecated ``foo`` argument.
- :class:`TableReport` no longer crashes on empty tables.

Deprecations
------------
- Removed the deprecated ``splitter`` parameter.
"""
    findings = check_patch_changelog(risky_patch, "0.12.1")
    errors = [f.message for f in findings if f.severity == "error"]
    warnings = [f.message for f in findings if f.severity == "warning"]

    assert len(errors) == 1
    assert "Deprecations" in errors[0]

    assert any("New Features" in w for w in warnings)
    assert any("[Changes]" in w and "'no longer'" in w for w in warnings)
    assert any("[Changes]" in w and "'no longer supported'" in w for w in warnings)
    assert any("[Bugfixes]" in w and "'deprecated'" in w for w in warnings)
    # The benign "no longer crashes" bugfix must NOT trigger a warning.
    assert not any("no longer crashes" in w for w in warnings)


def test_git_clean_and_on_tag_checks(tmp_path: Path):
    repo = _make_repo(tmp_path)
    write_version(repo / "skrub" / "VERSION.txt", "0.13.0")
    changes = (repo / "CHANGES.rst").read_text(encoding="utf-8")
    (repo / "CHANGES.rst").write_text(
        rename_ongoing_header(changes, "0.13.0"), encoding="utf-8"
    )

    def git(*args: str) -> None:
        subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test User")
    git("add", ".")
    git("commit", "-m", "Release 0.13.0")

    # Clean repo passes release check, but --on-tag fails before tagging.
    assert check_release_state(repo, "0.13.0", "release", check_clean=True) == []
    no_tag = check_release_state(
        repo, "0.13.0", "release", check_clean=True, on_tag=True
    )
    assert any("does not exist" in f.message for f in no_tag)

    # Tagging HEAD makes --on-tag pass.
    git("tag", "-a", "0.13.0", "-m", "Release 0.13.0")
    assert (
        check_release_state(repo, "0.13.0", "release", check_clean=True, on_tag=True)
        == []
    )

    # Modifying a tracked file fails the clean working tree check.
    (repo / "skrub" / "VERSION.txt").write_text("0.13.0\n\n", encoding="utf-8")
    dirty = check_release_state(repo, "0.13.0", "release", check_clean=True)
    assert any("Working tree is dirty" in f.message for f in dirty)


def test_real_0_12_0_tag_passes_release_check(tmp_path: Path):
    """Acceptance test: the real 0.12.0 release commit passes stage='release'."""
    probe = subprocess.run(
        ["git", "rev-parse", "--verify", "refs/tags/0.12.0^{commit}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip("Tag 0.12.0 not available in this git clone")

    (tmp_path / "skrub").mkdir()
    (tmp_path / "doc").mkdir()
    for rel in ("skrub/VERSION.txt", "CHANGES.rst", "doc/version.json"):
        content = subprocess.check_output(
            ["git", "show", f"0.12.0:{rel}"],
            cwd=REPO_ROOT,
        )
        (tmp_path / rel).write_bytes(content)

    findings = check_release_state(tmp_path, "0.12.0", "release", check_clean=False)
    assert findings == []

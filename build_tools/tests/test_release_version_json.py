"""Tests for build_tools._release.version_json."""

import copy
import json
from pathlib import Path

import pytest

from build_tools._release.version_json import (
    DEFAULT_MAX_ARCHIVED,
    check_version_json,
    dump_version_json,
    load_version_json,
    rotate_version_json,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_vj() -> list[dict]:
    return load_version_json(FIXTURES / "version_json_sample.json")


def test_rotate_minor_default_cap_and_legacy_preserved(sample_vj: list[dict]):
    original = copy.deepcopy(sample_vj)
    rotated = rotate_version_json(sample_vj, "0.13.0", "minor")

    # Input is never mutated.
    assert sample_vj == original

    # dev + stable + DEFAULT_MAX_ARCHIVED (5) = 7 entries.
    assert len(rotated) == 2 + DEFAULT_MAX_ARCHIVED
    assert rotated[0] == {
        "name": "0.14.dev0 (dev)",
        "version": "0.14.dev0",
        "url": "https://skrub-data.org/dev/",
    }
    assert rotated[1] == {
        "name": "0.13.0 (stable)",
        "version": "0.13.0",
        "url": "https://skrub-data.org/stable/",
        "preferred": True,
    }
    assert rotated[2] == {
        "name": "0.12.0",
        "version": "0.12.0",
        "url": "https://skrub-data.org/0.12/",
    }
    # Legacy "0.11" entry is preserved verbatim, and older entries beyond cap dropped.
    assert rotated[3] == {
        "name": "0.11",
        "version": "0.11",
        "url": "https://skrub-data.org/0.11/",
    }
    assert [e["version"] for e in rotated[2:]] == [
        "0.12.0",
        "0.11",
        "0.10.1",
        "0.9",
        "0.8",
    ]
    assert check_version_json(rotated, "0.13.0", "minor", "post") == []


def test_rotate_minor_custom_cap(sample_vj: list[dict]):
    rotated = rotate_version_json(sample_vj, "0.13.0", "minor", max_archived=3)
    assert [e["version"] for e in rotated[2:]] == ["0.12.0", "0.11", "0.10.1"]
    assert check_version_json(rotated, "0.13.0", "minor", "post", max_archived=3) == []


def test_rotate_patch_touches_only_stable(sample_vj: list[dict]):
    rotated = rotate_version_json(sample_vj, "0.12.1", "patch")
    assert rotated[0] == sample_vj[0]
    assert rotated[1] == {
        "name": "0.12.1 (stable)",
        "version": "0.12.1",
        "url": "https://skrub-data.org/stable/",
        "preferred": True,
    }
    assert rotated[2:] == sample_vj[2:]
    assert check_version_json(rotated, "0.12.1", "patch", "post") == []


def test_rotate_rejects_invalid_transitions(sample_vj: list[dict]):
    # Already rotated.
    with pytest.raises(ValueError, match="already applied"):
        rotate_version_json(sample_vj, "0.12.0", "minor")
    # Pre-release cannot become stable.
    with pytest.raises(ValueError, match="final release"):
        rotate_version_json(sample_vj, "0.13.0rc1", "minor")
    # Patch for wrong minor series.
    with pytest.raises(ValueError, match="series"):
        rotate_version_json(sample_vj, "0.11.1", "patch")
    # Minor downgrade.
    with pytest.raises(ValueError, match="newer than current stable"):
        rotate_version_json(sample_vj, "0.11.0", "minor")


def test_dump_version_json_formatting(sample_vj: list[dict]):
    dumped = dump_version_json(sample_vj)
    assert dumped.endswith("\n")
    assert not dumped.endswith("\n\n")
    assert '    {\n        "name":' in dumped
    assert json.loads(dumped) == sample_vj


def test_check_version_json_negative_cases(sample_vj: list[dict]):
    # Duplicate preferred flag.
    bad_pref = copy.deepcopy(sample_vj)
    bad_pref[2]["preferred"] = True
    errs = check_version_json(bad_pref, "0.13.0", "minor", "pre")
    assert any("preferred" in e for e in errs)

    # Wrong archived URL (the real 0.11.0 404 regression).
    bad_url = copy.deepcopy(sample_vj)
    bad_url[2]["url"] = "https://skrub-data.org/0.11.0/"
    errs = check_version_json(bad_url, "0.13.0", "minor", "pre")
    assert any("https://skrub-data.org/0.11/" in e for e in errs)

    # Out-of-order archives.
    bad_order = copy.deepcopy(sample_vj)
    bad_order[2], bad_order[3] = bad_order[3], bad_order[2]
    errs = check_version_json(bad_order, "0.13.0", "minor", "pre")
    assert any("strictly older" in e for e in errs)

    # Exceeding max_archived in post stage for minor.
    too_many = rotate_version_json(sample_vj, "0.13.0", "minor", max_archived=7)
    errs = check_version_json(too_many, "0.13.0", "minor", "post", max_archived=5)
    assert any("max_archived=5" in e for e in errs)

    # Pre-rotation in post stage fails.
    errs = check_version_json(sample_vj, "0.13.0", "minor", "post")
    assert any("stable entry must be '0.13.0'" in e for e in errs)

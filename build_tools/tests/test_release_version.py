"""Tests for build_tools._release.version."""

from pathlib import Path

import pytest

from build_tools._release.version import (
    expected_pre_versions,
    is_final_release,
    next_dev_version,
    parse_version,
    read_version,
    release_kind,
    write_version,
)


@pytest.mark.parametrize(
    ("raw", "major", "minor", "patch", "pre", "dev", "is_final"),
    [
        ("0.13.0", 0, 13, 0, None, None, True),
        ("0.12.1", 0, 12, 1, None, None, True),
        ("1.0.0", 1, 0, 0, None, None, True),
        ("0.13.0rc1", 0, 13, 0, ("rc", 1), None, False),
        ("0.13.0a2", 0, 13, 0, ("a", 2), None, False),
        ("0.13.0b0", 0, 13, 0, ("b", 0), None, False),
        ("0.13.dev0", 0, 13, None, None, 0, False),
    ],
)
def test_parse_version_valid(raw, major, minor, patch, pre, dev, is_final):
    parsed = parse_version(raw)
    assert parsed.major == major
    assert parsed.minor == minor
    assert parsed.patch == patch
    assert parsed.prerelease == pre
    assert parsed.dev == dev
    assert parsed.is_final is is_final
    assert parsed.major_minor == f"{major}.{minor}"


def test_parse_version_short_legacy():
    with pytest.raises(ValueError, match="Invalid skrub version"):
        parse_version("0.11")
    parsed = parse_version("0.11", allow_short=True)
    assert parsed.major == 0
    assert parsed.minor == 11
    assert parsed.patch is None
    assert parsed.is_short is True
    assert parsed.is_final is False


@pytest.mark.parametrize(
    "bad", ["", "v0.13.0", "0.13.0.0", "0.01.0", "0.13.dev", "abc"]
)
def test_parse_version_invalid(bad):
    with pytest.raises(ValueError, match="Invalid skrub version"):
        parse_version(bad)


def test_release_kind_and_helpers():
    assert release_kind("0.13.0") == "minor"
    assert release_kind("0.13.0rc1") == "minor"
    assert release_kind("0.12.1") == "patch"
    assert is_final_release("0.13.0") is True
    assert is_final_release("0.13.0rc1") is False
    assert is_final_release("0.13.dev0") is False
    assert is_final_release("not-a-version") is False

    with pytest.raises(ValueError, match="Expected a release version"):
        release_kind("0.13.dev0")


def test_next_dev_version():
    assert next_dev_version("0.13.0") == "0.14.dev0"
    assert next_dev_version("1.2.0") == "1.3.dev0"
    with pytest.raises(ValueError, match="Expected a release version"):
        next_dev_version("0.13.dev0")


def test_expected_pre_versions():
    assert expected_pre_versions("0.13.0") == ("0.13.dev0",)
    assert expected_pre_versions("0.12.1") == ("0.13.dev0", "0.12.0")
    assert expected_pre_versions("0.12.2") == ("0.13.dev0", "0.12.1")


def test_read_and_write_version(tmp_path: Path):
    version_file = tmp_path / "VERSION.txt"
    write_version(version_file, "0.13.0")
    assert version_file.read_bytes() == b"0.13.0\n"
    assert read_version(version_file) == "0.13.0"

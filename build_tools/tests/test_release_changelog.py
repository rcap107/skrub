"""Tests for build_tools._release.changelog."""

from pathlib import Path

import pytest

from build_tools._release.changelog import (
    ONGOING_HEADER,
    find_release_headers,
    has_ongoing_header,
    has_version_header,
    insert_ongoing_header,
    parse_subsections,
    prepare_post_changelog,
    previous_version,
    release_section,
    rename_ongoing_header,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_changes() -> str:
    return (FIXTURES / "changes_sample.txt").read_text(encoding="utf-8")


def test_find_release_headers(sample_changes: str):
    headers = find_release_headers(sample_changes)
    # Must NOT include the "Release history" document title.
    assert [h.raw_title for h in headers] == [
        "Ongoing Development",
        "0.12.0",
        "0.11.0",
        "Release 0.10.1",
    ]
    assert [h.version for h in headers] == [None, "0.12.0", "0.11.0", "0.10.1"]


def test_previous_version_strips_legacy_release_prefix(sample_changes: str):
    assert previous_version(sample_changes, "0.12.0") == "0.11.0"
    assert previous_version(sample_changes, "0.11.0") == "0.10.1"
    with pytest.raises(ValueError, match="No previous release"):
        previous_version(sample_changes, "0.10.1")
    with pytest.raises(ValueError, match="not found"):
        previous_version(sample_changes, "0.99.0")


def test_release_section_and_subsections(sample_changes: str):
    sec = release_section(sample_changes, "0.12.0")
    subs = parse_subsections(sec)
    assert list(subs.keys()) == ["New Features", "Changes", "Bugfixes", "Deprecations"]
    assert "SkrubLearner.with_sklearn_interface" in subs["New Features"]
    assert "splitter" in subs["Deprecations"]

    ongoing = release_section(sample_changes, None)
    ongoing_subs = parse_subsections(ongoing)
    assert ongoing_subs["New Features"] == ""
    assert ongoing_subs["Deprecations"] == ""
    assert "TableVectorizer" in ongoing_subs["Changes"]


def test_rename_ongoing_header_preserves_rest(sample_changes: str):
    updated = rename_ongoing_header(sample_changes, "0.13.0")
    assert not has_ongoing_header(updated)
    assert has_version_header(updated, "0.13.0")
    assert "\n0.13.0\n======\n" in updated

    # Everything from the 0.12.0 header downward must be untouched byte-for-byte.
    marker = "0.12.0\n======"
    assert updated.split(marker, 1)[1] == sample_changes.split(marker, 1)[1]

    # Re-running fails cleanly.
    with pytest.raises(ValueError, match="already contains"):
        rename_ongoing_header(updated, "0.13.0")
    with pytest.raises(ValueError, match=ONGOING_HEADER):
        rename_ongoing_header(updated, "0.14.0")


def test_insert_ongoing_header_and_prepare_post(sample_changes: str):
    post = prepare_post_changelog(sample_changes, "0.13.0")
    headers = find_release_headers(post)
    assert [h.version for h in headers[:3]] == [None, "0.13.0", "0.12.0"]

    # New Ongoing Development section is empty; 0.13.0 has the previous entries.
    ongoing_subs = parse_subsections(release_section(post, None))
    assert all(body == "" for body in ongoing_subs.values())
    rel_subs = parse_subsections(release_section(post, "0.13.0"))
    assert "TableVectorizer" in rel_subs["Changes"]

    # Re-running prepare_post_changelog fails instead of duplicating headers.
    with pytest.raises(ValueError, match="already applied"):
        prepare_post_changelog(post, "0.13.0")

    # Works too if Ongoing Development was already renamed to 0.13.0.
    renamed_only = rename_ongoing_header(sample_changes, "0.13.0")
    assert prepare_post_changelog(renamed_only, "0.13.0") == post
    assert insert_ongoing_header(renamed_only) == post

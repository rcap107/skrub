"""Release automation helpers for skrub (standard library only)."""

from .checks import Finding, check_patch_changelog, check_release_state
from .version import (
    ParsedVersion,
    is_final_release,
    next_dev_version,
    parse_version,
    read_version,
    release_kind,
    write_version,
)
from .version_json import (
    DEFAULT_MAX_ARCHIVED,
    check_version_json,
    dump_version_json,
    load_version_json,
    rotate_version_json,
    write_version_json,
)

__all__ = [
    "DEFAULT_MAX_ARCHIVED",
    "Finding",
    "ParsedVersion",
    "check_patch_changelog",
    "check_release_state",
    "check_version_json",
    "dump_version_json",
    "is_final_release",
    "load_version_json",
    "next_dev_version",
    "parse_version",
    "read_version",
    "release_kind",
    "rotate_version_json",
    "write_version",
    "write_version_json",
]

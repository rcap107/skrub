"""Version parsing and VERSION.txt helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

_FULL_VERSION_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)"
    r"(?:"
    r"\.(?P<patch>0|[1-9]\d*)(?:(?P<pre_kind>a|b|rc)(?P<pre_num>0|[1-9]\d*))?"
    r"|"
    r"\.dev(?P<dev>0|[1-9]\d*)"
    r")$"
)

_SHORT_VERSION_RE = re.compile(r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)$")


@dataclass(frozen=True)
class ParsedVersion:
    """Structured representation of a skrub version string."""

    raw: str
    major: int
    minor: int
    patch: int | None = None
    prerelease: tuple[str, int] | None = None
    dev: int | None = None

    @property
    def major_minor(self) -> str:
        return f"{self.major}.{self.minor}"

    @property
    def major_minor_tuple(self) -> tuple[int, int]:
        return (self.major, self.minor)

    @property
    def is_dev(self) -> bool:
        return self.dev is not None

    @property
    def is_prerelease(self) -> bool:
        return self.prerelease is not None

    @property
    def is_short(self) -> bool:
        return self.patch is None and self.dev is None

    @property
    def is_final(self) -> bool:
        return self.patch is not None and self.prerelease is None and self.dev is None

    @property
    def is_release(self) -> bool:
        """True for final releases (X.Y.Z) and pre-releases (X.Y.ZrcN)."""
        return self.patch is not None and self.dev is None


def parse_version(version: str, *, allow_short: bool = False) -> ParsedVersion:
    """Parse a skrub version string.

    Accepts ``X.Y.Z``, ``X.Y.Z(a|b|rc)N``, ``X.Y.devN``, and (when
    ``allow_short=True``) legacy archived ``X.Y`` versions from
    ``doc/version.json``.
    """
    cleaned = version.strip()
    match = _FULL_VERSION_RE.match(cleaned)
    if match is not None:
        patch = int(match.group("patch")) if match.group("patch") is not None else None
        pre_kind = match.group("pre_kind")
        pre_num = match.group("pre_num")
        prerelease = (pre_kind, int(pre_num)) if pre_kind is not None else None
        dev = int(match.group("dev")) if match.group("dev") is not None else None
        return ParsedVersion(
            raw=cleaned,
            major=int(match.group("major")),
            minor=int(match.group("minor")),
            patch=patch,
            prerelease=prerelease,
            dev=dev,
        )

    if allow_short:
        short_match = _SHORT_VERSION_RE.match(cleaned)
        if short_match is not None:
            return ParsedVersion(
                raw=cleaned,
                major=int(short_match.group("major")),
                minor=int(short_match.group("minor")),
            )

    raise ValueError(f"Invalid skrub version: {version!r}")


def read_version(path: Path) -> str:
    """Read and return the stripped version string from ``skrub/VERSION.txt``."""
    return path.read_text(encoding="utf-8").strip()


def write_version(path: Path, version: str) -> None:
    """Write ``version`` followed by a single newline to ``skrub/VERSION.txt``."""
    parse_version(version)
    path.write_text(f"{version.strip()}\n", encoding="utf-8")


def release_kind(version: str) -> Literal["minor", "patch"]:
    """Return ``'minor'`` for ``X.Y.0*`` and ``'patch'`` for ``X.Y.Z`` (Z > 0)."""
    parsed = parse_version(version)
    if not parsed.is_release or parsed.patch is None:
        raise ValueError(
            f"Expected a release version (X.Y.Z or X.Y.ZrcN), got {version!r}"
        )
    return "minor" if parsed.patch == 0 else "patch"


def is_final_release(version: str) -> bool:
    """Return True if ``version`` is a final release (strictly ``X.Y.Z``)."""
    try:
        return parse_version(version).is_final
    except ValueError:
        return False


def next_dev_version(version: str) -> str:
    """Compute the next dev version after a minor release (0.13.0 -> 0.14.dev0)."""
    parsed = parse_version(version)
    if not parsed.is_release:
        raise ValueError(f"Expected a release version, got {version!r}")
    return f"{parsed.major}.{parsed.minor + 1}.dev0"


def expected_pre_versions(version: str) -> tuple[str, ...]:
    """Return valid ``VERSION.txt`` values prior to preparing ``version``.

    - Minor release ``X.Y.0``: ``X.Y.dev0`` (or prior ``X.Y.0*`` pre-release).
    - Patch release ``X.Y.Z`` (Z > 0): ``X.(Y+1).dev0`` (linear patch from ``main``)
      or ``X.Y.(Z-1)`` (patch prepared directly on ``X.Y.X``).
    """
    parsed = parse_version(version)
    if not parsed.is_release or parsed.patch is None:
        raise ValueError(f"Expected a release version, got {version!r}")
    if parsed.patch == 0:
        return (f"{parsed.major}.{parsed.minor}.dev0",)
    return (
        f"{parsed.major}.{parsed.minor + 1}.dev0",
        f"{parsed.major}.{parsed.minor}.{parsed.patch - 1}",
    )

"""CHANGES.rst parsing and surgical editing helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass

ONGOING_HEADER = "Ongoing Development"
SUBSECTION_NAMES = ("New Features", "Changes", "Bugfixes", "Deprecations")

_EQ_UNDERLINE_RE = re.compile(r"^={3,}\s*$")
_DASH_UNDERLINE_RE = re.compile(r"^-{3,}\s*$")
_RELEASE_TITLE_RE = re.compile(
    r"^(?:Release\s+)?(?P<version>(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)"
    r"(?:(?:a|b|rc)(?:0|[1-9]\d*))?)$"
)


@dataclass(frozen=True)
class ReleaseHeader:
    """A top-level release section header in ``CHANGES.rst``."""

    raw_title: str
    version: str | None  # None for "Ongoing Development"
    start_line: int  # 0-based index of the title line
    body_start: int  # 0-based index of the first line after the === underline
    end_line: int  # 0-based index of the next release header (or len(lines))


def find_release_headers(text: str) -> list[ReleaseHeader]:
    """Locate all release sections (including ``Ongoing Development``) in order."""
    lines = text.splitlines()
    raw_matches: list[tuple[str, str | None, int]] = []

    for i in range(len(lines) - 1):
        title = lines[i].strip()
        underline = lines[i + 1]
        if not title or not _EQ_UNDERLINE_RE.match(underline):
            continue
        # Skip overline+underline document titles like "=== / Release history / ==="
        if i > 0 and _EQ_UNDERLINE_RE.match(lines[i - 1]):
            continue

        if title.lower() == ONGOING_HEADER.lower():
            raw_matches.append((title, None, i))
            continue

        ver_match = _RELEASE_TITLE_RE.match(title)
        if ver_match is not None:
            raw_matches.append((title, ver_match.group("version"), i))

    headers: list[ReleaseHeader] = []
    for idx, (raw_title, version, start_line) in enumerate(raw_matches):
        end_line = raw_matches[idx + 1][2] if idx + 1 < len(raw_matches) else len(lines)
        headers.append(
            ReleaseHeader(
                raw_title=raw_title,
                version=version,
                start_line=start_line,
                body_start=start_line + 2,
                end_line=end_line,
            )
        )
    return headers


def has_ongoing_header(text: str) -> bool:
    """Return True if ``CHANGES.rst`` contains an ``Ongoing Development`` header."""
    return any(h.version is None for h in find_release_headers(text))


def has_version_header(text: str, version: str) -> bool:
    """Return True if ``CHANGES.rst`` contains a header for ``version``."""
    return any(h.version == version for h in find_release_headers(text))


def release_section(text: str, version: str | None) -> str:
    """Extract the RST body of a release section (or Ongoing Development if None)."""
    lines = text.splitlines()
    for header in find_release_headers(text):
        if header.version == version:
            body = "\n".join(lines[header.body_start : header.end_line])
            return body.strip("\n")
    label = ONGOING_HEADER if version is None else version
    raise ValueError(f"Release section {label!r} not found in CHANGES.rst")


def parse_subsections(section_rst: str) -> dict[str, str]:
    """Parse ``Title / ---`` subsections within a release section body."""
    lines = section_rst.splitlines()
    subsection_starts: list[tuple[str, int]] = []

    for i in range(len(lines) - 1):
        title = lines[i].strip()
        underline = lines[i + 1]
        if title and _DASH_UNDERLINE_RE.match(underline):
            subsection_starts.append((title, i))

    result: dict[str, str] = {}
    for idx, (title, start) in enumerate(subsection_starts):
        end = (
            subsection_starts[idx + 1][1]
            if idx + 1 < len(subsection_starts)
            else len(lines)
        )
        body = "\n".join(lines[start + 2 : end]).strip()
        result[title] = body
    return result


def extract_bullets(subsection_body: str) -> list[str]:
    """Split a subsection body into individual top-level bullet entries."""
    if not subsection_body.strip():
        return []
    bullets: list[list[str]] = []
    for line in subsection_body.splitlines():
        if re.match(r"^\s*[-*]\s+", line) and not line.startswith(" "):
            bullets.append([line])
        elif bullets:
            bullets[-1].append(line)
        elif line.strip():
            bullets.append([line])
    return ["\n".join(b).strip() for b in bullets]


def empty_ongoing_block() -> str:
    """Return the canonical empty ``Ongoing Development`` RST block."""
    parts = [ONGOING_HEADER, "=" * len(ONGOING_HEADER), ""]
    for name in SUBSECTION_NAMES:
        parts.extend([name, "-" * len(name), ""])
    return "\n".join(parts)


def rename_ongoing_header(text: str, version: str) -> str:
    """Replace the ``Ongoing Development`` header with ``version`` in place.

    Preserves every other line (including sections below) untouched.
    """
    if has_version_header(text, version):
        raise ValueError(f"CHANGES.rst already contains a header for {version!r}")

    headers = find_release_headers(text)
    ongoing = [h for h in headers if h.version is None]
    if not ongoing:
        raise ValueError(
            f"CHANGES.rst does not contain an {ONGOING_HEADER!r} header to rename"
        )
    if len(ongoing) > 1:
        raise ValueError(f"CHANGES.rst contains multiple {ONGOING_HEADER!r} headers")

    target = ongoing[0]
    lines = text.splitlines(keepends=True)
    line_ending = "\r\n" if lines[target.start_line].endswith("\r\n") else "\n"
    lines[target.start_line] = f"{version}{line_ending}"
    lines[target.start_line + 1] = f"{'=' * len(version)}{line_ending}"
    return "".join(lines)


def insert_ongoing_header(text: str) -> str:
    """Insert an empty Ongoing Development section above the first release header."""
    if has_ongoing_header(text):
        raise ValueError(f"CHANGES.rst already contains an {ONGOING_HEADER!r} header")

    headers = find_release_headers(text)
    if not headers:
        raise ValueError("No release headers found in CHANGES.rst")

    first = headers[0]
    lines = text.splitlines(keepends=True)
    line_ending = "\r\n" if lines[first.start_line].endswith("\r\n") else "\n"
    block = empty_ongoing_block().replace("\n", line_ending) + line_ending
    lines.insert(first.start_line, block)
    return "".join(lines)


def prepare_post_changelog(text: str, version: str) -> str:
    """Update ``CHANGES.rst`` on ``main`` after releasing ``version``.

    - Normal case on ``main`` (``Ongoing Development`` present, ``version`` absent):
      renames ``Ongoing Development`` to ``version`` and inserts a fresh empty
      ``Ongoing Development`` section above it.
    - If ``version`` is already present and ``Ongoing Development`` is absent:
      inserts a fresh empty ``Ongoing Development`` section above ``version``.
    - If both are already present: raises ``ValueError`` (already post-released).
    """
    ongoing = has_ongoing_header(text)
    has_ver = has_version_header(text, version)
    if ongoing and has_ver:
        raise ValueError(
            f"CHANGES.rst already has both {ONGOING_HEADER!r} and {version!r}; "
            "post-release edit appears to be already applied."
        )
    if ongoing:
        renamed = rename_ongoing_header(text, version)
        return insert_ongoing_header(renamed)
    if has_ver:
        return insert_ongoing_header(text)
    raise ValueError(f"CHANGES.rst contains neither {ONGOING_HEADER!r} nor {version!r}")


def previous_version(text: str, version: str) -> str:
    """Return the version string of the release immediately preceding ``version``."""
    headers = [h for h in find_release_headers(text) if h.version is not None]
    for idx, header in enumerate(headers):
        if header.version == version:
            if idx + 1 >= len(headers) or headers[idx + 1].version is None:
                raise ValueError(
                    f"No previous release found after {version!r} in CHANGES.rst"
                )
            return headers[idx + 1].version
    raise ValueError(f"Release {version!r} not found in CHANGES.rst")

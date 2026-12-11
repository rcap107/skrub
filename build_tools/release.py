#!/usr/bin/env python3
"""Release automation CLI for skrub (Step 1: local file helpers & checks).

Standard library only (Python >= 3.11).
"""

from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path

try:
    from ._release.changelog import prepare_post_changelog, rename_ongoing_header
    from ._release.checks import Finding, check_release_state
    from ._release.version import (
        next_dev_version,
        read_version,
        release_kind,
    )
    from ._release.version_json import (
        DEFAULT_MAX_ARCHIVED,
        dump_version_json,
        load_version_json,
        rotate_version_json,
    )
except ImportError:
    from _release.changelog import prepare_post_changelog, rename_ongoing_header
    from _release.checks import Finding, check_release_state
    from _release.version import (
        next_dev_version,
        read_version,
        release_kind,
    )
    from _release.version_json import (
        DEFAULT_MAX_ARCHIVED,
        dump_version_json,
        load_version_json,
        rotate_version_json,
    )

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent


def _print_findings(findings: list[Finding]) -> int:
    errors = 0
    for finding in findings:
        tag = "ERROR" if finding.severity == "error" else "WARN "
        stream = sys.stderr if finding.severity == "error" else sys.stdout
        print(f"[{tag}] {finding.message}", file=stream)
        if finding.severity == "error":
            errors += 1
    return errors


def _unified_diff(old: str, new: str, rel_path: str) -> str:
    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
        )
    )


def _cmd_check(args: argparse.Namespace) -> int:
    findings = check_release_state(
        args.repo_root,
        args.version,
        args.stage,
        check_clean=not args.allow_dirty,
        on_tag=args.on_tag,
        max_archived=args.max_archived,
    )
    errors = _print_findings(findings)
    if errors:
        return 1
    print(f"OK: {args.version} passed stage={args.stage!r} checks.")
    return 0


def _cmd_prepare_files(args: argparse.Namespace) -> int:
    repo_root: Path = args.repo_root
    version: str = args.version

    findings = check_release_state(
        repo_root,
        version,
        "pre",
        check_clean=not args.allow_dirty,
    )
    if _print_findings(findings):
        return 1

    version_path = repo_root / "skrub" / "VERSION.txt"
    changes_path = repo_root / "CHANGES.rst"

    old_version_text = version_path.read_text(encoding="utf-8")
    new_version_text = f"{version}\n"

    old_changes_text = changes_path.read_text(encoding="utf-8")
    try:
        new_changes_text = rename_ongoing_header(old_changes_text, version)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    edits = [
        (version_path, "skrub/VERSION.txt", old_version_text, new_version_text),
        (changes_path, "CHANGES.rst", old_changes_text, new_changes_text),
    ]

    if args.dry_run:
        for _, rel, old, new in edits:
            diff = _unified_diff(old, new, rel)
            if diff:
                print(diff, end="")
        print(f"\nDry run complete for {version} (no files modified).")
        return 0

    for path, rel, old, new in edits:
        if old != new:
            path.write_text(new, encoding="utf-8")
            print(f"Updated {rel}")

    print(
        f"Prepared release files for {version}. "
        f"Review 'git diff' and run: "
        f"python build_tools/release.py check {version} --stage release --allow-dirty"
    )
    return 0


def _cmd_post_files(args: argparse.Namespace) -> int:
    repo_root: Path = args.repo_root
    version: str = args.version

    try:
        kind = release_kind(version)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    # Validate clean tree and pre-post state on main.
    findings = check_release_state(
        repo_root,
        version,
        "pre",
        check_clean=not args.allow_dirty,
        max_archived=args.max_archived,
    )
    # Filter out patch changelog warnings/errors during post-files since the
    # release has already been cut and we are only syncing main's metadata.
    if kind == "patch":
        findings = [
            f for f in findings if not f.message.startswith(f"Patch release {version}")
        ]
    if _print_findings(findings):
        return 1

    version_path = repo_root / "skrub" / "VERSION.txt"
    changes_path = repo_root / "CHANGES.rst"
    version_json_path = repo_root / "doc" / "version.json"

    old_version_text = version_path.read_text(encoding="utf-8")
    if kind == "minor":
        new_version_text = f"{next_dev_version(version)}\n"
    else:
        # Patch post-release leaves main's VERSION.txt untouched.
        _ = read_version(version_path)
        new_version_text = old_version_text

    old_changes_text = changes_path.read_text(encoding="utf-8")
    try:
        new_changes_text = prepare_post_changelog(old_changes_text, version)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    old_vj_text = version_json_path.read_text(encoding="utf-8")
    try:
        old_vj_data = load_version_json(version_json_path)
        new_vj_data = rotate_version_json(
            old_vj_data,
            version,
            kind,
            max_archived=args.max_archived,
        )
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    new_vj_text = dump_version_json(new_vj_data)

    edits = [
        (version_path, "skrub/VERSION.txt", old_version_text, new_version_text),
        (changes_path, "CHANGES.rst", old_changes_text, new_changes_text),
        (version_json_path, "doc/version.json", old_vj_text, new_vj_text),
    ]

    if args.dry_run:
        for _, rel, old, new in edits:
            if old != new:
                print(_unified_diff(old, new, rel), end="")
        print(f"\nDry run complete for post-{version} (no files modified).")
        return 0

    for path, rel, old, new in edits:
        if old != new:
            path.write_text(new, encoding="utf-8")
            print(f"Updated {rel}")

    print(
        f"Prepared post-release files for {version}. "
        f"Review 'git diff' and run: "
        f"python build_tools/release.py check {version} --stage post --allow-dirty"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="release.py",
        description="Release helper CLI for skrub.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--repo-root",
            type=Path,
            default=DEFAULT_REPO_ROOT,
            help="Path to the repository root (default: %(default)s)",
        )
        p.add_argument(
            "--allow-dirty",
            action="store_true",
            help="Skip the clean git working tree check.",
        )

    p_check = sub.add_parser(
        "check",
        help="Validate VERSION.txt, CHANGES.rst, and doc/version.json for a stage.",
    )
    p_check.add_argument("version", help="Target release version, e.g. 0.13.0")
    p_check.add_argument(
        "--stage",
        choices=("pre", "release", "post"),
        required=True,
        help="Release lifecycle stage to validate.",
    )
    p_check.add_argument(
        "--on-tag",
        action="store_true",
        help="Verify HEAD matches the local git tag (valid with --stage release).",
    )
    p_check.add_argument(
        "--max-archived",
        type=int,
        default=DEFAULT_MAX_ARCHIVED,
        help="Maximum archived versions allowed in doc/version.json (default: 5).",
    )
    _add_common(p_check)
    p_check.set_defaults(func=_cmd_check)

    p_prep = sub.add_parser(
        "prepare-files",
        help="Update skrub/VERSION.txt and CHANGES.rst for a release commit.",
    )
    p_prep.add_argument("version", help="Target release version, e.g. 0.13.0")
    p_prep.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned unified diffs without modifying any files.",
    )
    _add_common(p_prep)
    p_prep.set_defaults(func=_cmd_prepare_files)

    p_post = sub.add_parser(
        "post-files",
        help="Update VERSION.txt, CHANGES.rst, and doc/version.json for post-release.",
    )
    p_post.add_argument("version", help="Released version, e.g. 0.13.0 or 0.12.1")
    p_post.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned unified diffs without modifying any files.",
    )
    p_post.add_argument(
        "--max-archived",
        type=int,
        default=DEFAULT_MAX_ARCHIVED,
        help="Maximum archived versions to keep in doc/version.json (default: 5).",
    )
    _add_common(p_post)
    p_post.set_defaults(func=_cmd_post_files)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

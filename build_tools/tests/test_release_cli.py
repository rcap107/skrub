"""End-to-end CLI tests for build_tools/release.py."""

import shutil
from pathlib import Path

from build_tools import release
from build_tools._release.version import write_version
from build_tools._release.version_json import load_version_json

FIXTURES = Path(__file__).parent / "fixtures"


def _make_repo(tmp_path: Path) -> Path:
    (tmp_path / "skrub").mkdir(parents=True)
    (tmp_path / "doc").mkdir(parents=True)
    write_version(tmp_path / "skrub" / "VERSION.txt", "0.13.dev0")
    shutil.copyfile(FIXTURES / "changes_sample.txt", tmp_path / "CHANGES.rst")
    shutil.copyfile(
        FIXTURES / "version_json_sample.json",
        tmp_path / "doc" / "version.json",
    )
    return tmp_path


def test_cli_prepare_files_dry_run_and_apply(tmp_path: Path, capsys):
    repo = _make_repo(tmp_path)
    # Create a pre-existing doc/CHANGES.rst build artifact to assert it is untouched.
    doc_changes = repo / "doc" / "CHANGES.rst"
    doc_changes.write_text("DO NOT TOUCH\n", encoding="utf-8")

    before_version = (repo / "skrub" / "VERSION.txt").read_text(encoding="utf-8")
    before_changes = (repo / "CHANGES.rst").read_text(encoding="utf-8")

    # --dry-run prints unified diff and modifies nothing.
    rc = release.main(
        [
            "prepare-files",
            "0.13.0",
            "--dry-run",
            "--allow-dirty",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "-0.13.dev0" in out
    assert "+0.13.0" in out
    assert "-Ongoing Development" in out
    assert (repo / "skrub" / "VERSION.txt").read_text(
        encoding="utf-8"
    ) == before_version
    assert (repo / "CHANGES.rst").read_text(encoding="utf-8") == before_changes

    # Real run applies edits and passes stage=release check.
    rc = release.main(
        ["prepare-files", "0.13.0", "--allow-dirty", "--repo-root", str(repo)]
    )
    assert rc == 0
    assert (repo / "skrub" / "VERSION.txt").read_text(encoding="utf-8") == "0.13.0\n"
    assert doc_changes.read_text(encoding="utf-8") == "DO NOT TOUCH\n"

    rc = release.main(
        [
            "check",
            "0.13.0",
            "--stage",
            "release",
            "--allow-dirty",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc == 0

    # Re-running prepare-files fails cleanly rather than corrupting files.
    rc = release.main(
        ["prepare-files", "0.13.0", "--allow-dirty", "--repo-root", str(repo)]
    )
    assert rc == 1


def test_cli_post_files_minor_and_patch(tmp_path: Path, capsys):
    # Minor post-files
    minor_repo = _make_repo(tmp_path / "minor")
    rc = release.main(
        [
            "post-files",
            "0.13.0",
            "--dry-run",
            "--allow-dirty",
            "--repo-root",
            str(minor_repo),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "+0.14.dev0" in out
    assert '"0.13.0 (stable)"' in out
    # Still unchanged after dry-run.
    assert (minor_repo / "skrub" / "VERSION.txt").read_text(
        encoding="utf-8"
    ) == "0.13.dev0\n"

    rc = release.main(
        ["post-files", "0.13.0", "--allow-dirty", "--repo-root", str(minor_repo)]
    )
    assert rc == 0
    assert (minor_repo / "skrub" / "VERSION.txt").read_text(
        encoding="utf-8"
    ) == "0.14.dev0\n"
    vj = load_version_json(minor_repo / "doc" / "version.json")
    assert len(vj) == 7  # dev + stable + 5 archived
    assert (
        release.main(
            [
                "check",
                "0.13.0",
                "--stage",
                "post",
                "--allow-dirty",
                "--repo-root",
                str(minor_repo),
            ]
        )
        == 0
    )

    # Re-running post-files fails cleanly.
    assert (
        release.main(
            ["post-files", "0.13.0", "--allow-dirty", "--repo-root", str(minor_repo)]
        )
        == 1
    )

    # Patch post-files leaves VERSION.txt untouched and updates only stable.
    patch_repo = _make_repo(tmp_path / "patch")
    rc = release.main(
        ["post-files", "0.12.1", "--allow-dirty", "--repo-root", str(patch_repo)]
    )
    assert rc == 0
    assert (patch_repo / "skrub" / "VERSION.txt").read_text(
        encoding="utf-8"
    ) == "0.13.dev0\n"
    vj_patch = load_version_json(patch_repo / "doc" / "version.json")
    assert vj_patch[1]["version"] == "0.12.1"
    assert (
        release.main(
            [
                "check",
                "0.12.1",
                "--stage",
                "post",
                "--allow-dirty",
                "--repo-root",
                str(patch_repo),
            ]
        )
        == 0
    )


def test_cli_prepare_files_patch_aborts_on_deprecations(tmp_path: Path, capsys):
    repo = _make_repo(tmp_path)
    # Inject a deprecation into Ongoing Development.
    changes_path = repo / "CHANGES.rst"
    text = changes_path.read_text(encoding="utf-8")
    text = text.replace(
        "Deprecations\n------------\n",
        "Deprecations\n------------\n- Deprecated ``old_param``.\n",
        1,
    )
    changes_path.write_text(text, encoding="utf-8")

    rc = release.main(
        ["prepare-files", "0.12.1", "--allow-dirty", "--repo-root", str(repo)]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "Deprecations" in err
    # Must abort before writing VERSION.txt.
    assert (repo / "skrub" / "VERSION.txt").read_text(encoding="utf-8") == "0.13.dev0\n"

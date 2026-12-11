# Release automation plan

**Status:** Step 1 in progress
**Date:** 2026-12-04
**Scope:** incrementally automate the mechanical parts of `RELEASE_PROCESS.rst`,
keep every state-changing action human-initiated, and design the branch policy so
a future cherry-pick (backport) release does not require reworking the tooling.

Current repository state used for the examples below (do not hardcode these):
`skrub/VERSION.txt` = `0.13.dev0`, latest release `0.12.0`, latest release line
`0.12.X`, active development line `main`.

---

## 1. Decisions already made

| # | Decision | Consequence |
|---|---|---|
| 1 | Human in the loop: every mutation is a local command a maintainer runs | No scheduled or auto-triggered workflows that push branches or upload. CI only validates and (variant B) publishes after an approval gate. |
| 2 | Incremental rollout: ship low-risk wins first | Step 1 (local file edits & checks) and Step 2 (PR guardrail + `stable` symlink + doc update) land and get exercised before PyPI Trusted Publishing (Step 3) and git/PR orchestration (Step 4). |
| 3 | No backports for now | Default patch path is **linear** mode. Backport cherry-pick tooling is deferred to Step 5. |
| 4 | Minors may contain breaking changes, patches must not | Patch releases may ship non-breaking additions and fixes from `main`. Enforced via `Deprecations` error + wording warnings (including `deprecated`). |
| 5 | Backport capability must remain reachable | Step 4's branch-commit auditor handles both linear and backport history via `patch-id` equivalence. |
| 6 | Notes are derived deterministically from `CHANGES.rst` | No summarization. Optional human `--highlights` file is the only editorial input. Social drafts are deferred to Step 5 and never auto-posted. |
| 7 | Tags are signed locally | `release tag` uses `git tag -s`; no signing key material in CI. `--no-sign` falls back to annotated `git tag -a`. |
| 8 | Pure Python standard library for `build_tools/_release/` | Python ≥3.11 stdlib only, so CLI & CI validation jobs run without bootstrapping pixi or third-party deps. |

Non-goals:

- no LLM-written release notes or blog posts;
- no automatic social posting, no automatic GitHub Discussion creation;
- no automatic PR merge, no automatic merge-mode toggling;
- no GPG key in CI secrets;
- no replacement of the conda-forge autotick bot;
- no changes to `skrub/VERSION.txt` as the single version source.

---

## 2. Current process mapped to automation

| `RELEASE_PROCESS.rst` step | Automation | Step |
|---|---|---|
| `VERSION.txt` bump, changelog header, `version.json` rotation | `release prepare-files` / `release post-files` (pure, unit-tested) | Step 1 |
| Version/changelog/`version.json`/deprecation consistency | `release check --stage pre\|release\|post` | Step 1 |
| Guard release PRs in CI | `.github/workflows/release-check.yml` | Step 2 |
| Website `stable` symlink | `build_tools/circle/push_doc.sh` (final `X.Y.Z`, never downgrades) | Step 2 |
| Updated release guide | `RELEASE_PROCESS.rst` | Step 2 |
| GitHub Release notes | `release notes --format github` | Step 3 |
| Build sdist+wheel, `twine check`, clean-env wheel test (`pytest` + `numpydoc`) | CI `build` + `test-wheel` (Variant B) or local `release build`/`test-wheel` (Variant A) | Step 3 |
| PyPI upload + GitHub Release | CI `publish` (Trusted Publishing after `pypi` approval gate) + `github-release` | Step 3 |
| Create/push `X.Y.X` + release/post PRs, signed tag, status | `release prepare`, `release post`, `release tag`, `release status` | Step 4 |
| Branch/commit/squash-merge audit | `check_branch_commits` in `release check` & CI | Step 4 |
| Enable rebase option, merge, disable | manual (documented) | manual |
| Conda-forge recipe | manual review of the autotick PR | manual |
| Backport cherry-picks & social drafts | `prepare patch --policy backport`, `notes --format social` | Step 5 (deferred) |

---

## 3. Architecture

### 3.1 File map

Step 1:

```
build_tools/release.py                     # CLI entry point (stdlib-only)
build_tools/_release/__init__.py
build_tools/_release/version.py            # VERSION.txt, parse/bump/final checks
build_tools/_release/changelog.py          # headers, subsections, rename/insert/post
build_tools/_release/version_json.py       # rotation (max_archived=5), validation
build_tools/_release/checks.py             # stage-aware invariants, patch breaking-change guard
build_tools/tests/test_release_*.py
build_tools/tests/fixtures/*.txt           # .txt so pre-commit rst-backticks does not trip on real CHANGES snippets
.github/workflows/testing.yml              # dedicated lightweight job: `pytest build_tools/tests`
```

Step 2:

```
.github/workflows/release-check.yml        # PRs to '[0-9]*.[0-9]*.X'
build_tools/circle/push_doc.sh             # safe `stable` symlink update on final X.Y.Z
RELEASE_PROCESS.rst                        # updated to use Step 1 helpers + automatic symlink
```

Step 3:

```
build_tools/_release/notes.py              # RST -> Markdown (`--format github`)
.github/workflows/release.yml              # Variant B: validate/build/test-wheel/publish/github-release
```

Step 4:

```
build_tools/_release/gitops.py             # branch/tag/push/PR helpers
build_tools/_release/checks.py             # + check_branch_commits (trailers + patch-id)
pyproject.toml                             # optional [tool.pixi.feature.release] if needed
```

Never written by the tooling: `doc/CHANGES.rst`, `doc/RELEASE_PROCESS.rst`,
`doc/CONTRIBUTING.rst` (build-time copies created by `doc/conf.py`).

### 3.2 CLI surface

Step 1 (working-tree-only, no git mutations):

```
release check         X.Y.Z --stage pre|release|post [--on-tag] [--allow-dirty] [--max-archived 5]
release prepare-files X.Y.Z [--dry-run]
release post-files    X.Y.Z [--dry-run] [--max-archived 5]
```

Step 3:

```
release notes         X.Y.Z --format github [--output PATH|-] [--highlights PATH]
                            [--previous-tag TAG] [--strict]
```

Step 4 (wraps Step 1's pure file edits with git/PR orchestration):

```
release prepare       minor X.Y.0 [--push] [--open-pr] [--dry-run]
release prepare       patch X.Y.Z [--policy linear|backport] [--cherry-pick SHA...]
                                  [--push] [--open-pr] [--dry-run]
release post          minor X.Y.0 | patch X.Y.Z [--push] [--open-pr] [--dry-run]
release tag           X.Y.Z [--no-sign] [--push]
release status        X.Y.Z
# Variant A fallback only (if Trusted Publishing is not used)
release build         X.Y.Z
release test-wheel    X.Y.Z
release upload        X.Y.Z [--yes]
release verify        X.Y.Z
```

Common flags: `--repo-root PATH`, `--dry-run`, `--upstream-remote upstream`,
`--push-remote origin`, `--repo skrub-data/skrub`, `--verbose`.

Behavioural rules:

- Local-only by default: `--push` and `--open-pr` are opt-in (human in the loop).
- `--dry-run` prints the planned unified diff (and commits in Step 4), touches nothing.
- On any failed check the command aborts before modifying files or pushing.
- Re-running an already-applied file edit or prepare command fails cleanly rather
  than creating duplicate headers or commits.

### 3.3 Core functions (pure, stdlib-only, no network)

```python
# version.py
parse_version(version: str) -> ParsedVersion
read_version(path: Path) -> str
write_version(path: Path, version: str) -> None
next_dev_version(version: str) -> str            # 0.13.0 -> 0.14.dev0
release_kind(version: str) -> Literal["minor", "patch"]
is_final_release(version: str) -> bool           # strictly X.Y.Z (no dev/rc/a/b)

# changelog.py
release_section(text: str, version: str) -> str
parse_subsections(section_rst: str) -> dict[str, str]
rename_ongoing_header(text: str, version: str) -> str
insert_ongoing_header(text: str) -> str
prepare_post_changelog(text: str, version: str) -> str
previous_version(text: str, version: str) -> str

# version_json.py
DEFAULT_MAX_ARCHIVED = 5
rotate_version_json(data: list[dict], version: str, kind: str,
                    max_archived: int = DEFAULT_MAX_ARCHIVED) -> list[dict]
check_version_json(data: list[dict], version: str, kind: str,
                   stage: str, max_archived: int = DEFAULT_MAX_ARCHIVED) -> list[Finding]

# checks.py
@dataclass(frozen=True)
class Finding:
    severity: Literal["error", "warning"]
    message: str

check_release_state(repo_root: Path, version: str, stage: Literal["pre", "release", "post"],
                    *, check_clean: bool = True, on_tag: bool = False,
                    max_archived: int = DEFAULT_MAX_ARCHIVED) -> list[Finding]
# Step 4:
check_branch_commits(repo, base, main, version) -> ModeReport

# Step 3 (notes.py):
render_release_body(section_rst: str, version: str, prev: str, kind: str,
                    highlights: str | None = None, *, strict: bool = False) -> str
```

`Finding` has `severity` (`error`/`warning`) and a message; the CLI exits
non-zero only on errors.

---

## 4. Lifecycle stages, branch policy, and breaking-change guard

### 4.1 Three lifecycle stages for `release check`

Because `VERSION.txt`, `CHANGES.rst`, and `doc/version.json` intentionally have
different contents at each stage of a release, `release check X.Y.Z` requires an
explicit `--stage`:

| Stage | Where it runs | `VERSION.txt` | `CHANGES.rst` | `doc/version.json` |
|---|---|---|---|---|
| `pre` | On `main` before creating release branch | `X.Y.dev0` (minor) or `X.(Y+1).dev0` (linear patch from `main`) | Has `Ongoing Development`, does **not** have `X.Y.Z` | Valid structure (`dev` + `stable` + archived); `stable` != `X.Y.Z` |
| `release` | Release PR (`release-X.Y.Z -> X.Y.X`), pre-tag, or CI `--on-tag` | `X.Y.Z` | Has `X.Y.Z`, does **not** have `Ongoing Development` | Valid structure (still **pre-rotation**, since rotation happens in `post`) |
| `post` | Post-release PR (`post-X.Y.Z -> main`) | `X.(Y+1).dev0` (minor) or unchanged `*.dev0` (patch) | Has empty `Ongoing Development` directly above `X.Y.Z` | Rotated: `X.Y.Z (stable)`, `dev` matches `VERSION.txt`, archived URLs `/MAJOR.MINOR/`, ≤ `max_archived` |

Note: on `--stage release --on-tag` (CI tag validation), the "tag must not already
exist" check is replaced by "HEAD matches the tag and is on `X.Y.X`".

### 4.2 Branch policy & commit auditing (Step 4)

- **Minor release (`X.Y.0`)**: requires two refs when opening a PR:
  1. Base branch `upstream/X.Y.X` created at `upstream/main` (note: maintainers who
     disable pushing to `upstream` can create `X.Y.X` via GitHub UI or `gh api`).
  2. PR head branch `origin/release-X.Y.0` containing the `Release X.Y.0` prep
     commit (`Release-Prep: X.Y.0`), targeting `upstream/X.Y.X`.
- **Linear patch release (`X.Y.Z`, `Z > 0`)**: because `upstream/X.Y.X` and
  `upstream/main` diverge immediately after `X.Y.0` (the `X.Y.0` release commit
  lives on `X.Y.X`, while `post X.Y.0` lives on `main`), preparing a linear patch
  replays the post-`post-X.Y.0` commits from `main` onto `upstream/X.Y.X` (with an
  empty `Ongoing Development` pre-inserted so changelog hunks apply cleanly), then
  commits `Release X.Y.Z`.
- **Backport patch release (Step 5, deferred)**: starts from `upstream/X.Y.X`,
  inserts an empty `Ongoing Development` header, cherry-picks selected SHAs, and
  renames to `X.Y.Z`.
- **Unified `check_branch_commits` audit (Step 4)**: inspects the release PR
  commits against `base..HEAD` (where `base` is `upstream/X.Y.X` on a PR, or the
  previous release tag / merge-base when checking a merged tag):
  - Every `Release-Prep: X.Y.Z` commit is **only** accepted if it modifies strictly
    the allowed release files (`skrub/VERSION.txt`, `CHANGES.rst`, optional
    `release/highlights-X.Y.Z.md`) — preventing a squash-merged multi-commit PR from
    passing even if the trailer is kept.
  - Every non-prep commit must either be an ancestor of `upstream/main`, match a
    commit in `upstream/X.Y.X..upstream/main` by `git patch-id`, or be explicitly
    justified via `Release-Allow-Unmatched: <sha>` in the release commit.
- **`post` on `main`**:
  - On `main`, `skrub/VERSION.txt` is still `0.13.dev0` (never `0.13.0`), and
    `CHANGES.rst` still has `Ongoing Development`.
  - `post` bumps `VERSION.txt` (`0.13.dev0 -> 0.14.dev0` for minor; unchanged for
    patch), renames `Ongoing Development` → `X.Y.Z` and inserts a fresh empty
    `Ongoing Development` above it, and rotates `doc/version.json`.
  - In Step 4, `release post` warns if `upstream/main` has moved past the `X.Y.Z`
    fork point so entries merged after branching aren't accidentally swept into
    `X.Y.Z`. (In future backport mode, `post patch` moves only the backported
    entries instead of renaming `Ongoing Development` wholesale.)

### 4.3 Commit trailers (Step 4)

```
Release-Prep: 0.13.0                  # every script-generated release commit
Release-Post: 0.13.0                  # post-release commit on main
Release-Allow-Unmatched: <sha> ...    # escape hatch; lives in the release commit
```

### 4.4 Breaking-change guard for patches (Step 1)

For a patch release (`Z > 0`), `check` parses the target changelog section
(`Ongoing Development` in `--stage pre`, or `X.Y.Z` in `--stage release`):

- **error** if the `Deprecations` subsection is non-empty, with explicit
  remediation ("release a minor instead, or backport only fixes");
- **warning** if `New Features` is non-empty ("non-breaking additions are allowed
  by policy; confirm intended");
- **warning** for breaking-change wording:
  - `deprecated`, `removed`, `renamed`, `backwards incompatible`, `no longer supported`
    (word-boundary, case-insensitive) across **all** subsections (including
    `Bugfixes`, in case a deprecation is misplaced there);
  - bare `no longer` only in `Changes` and `New Features` (excluded from `Bugfixes`
    where `"no longer fails/raises/ignores"` is standard phrasing).

---

## 5. `doc/version.json` rotation (confirmed against the current file)

Current (`doc/version.json`, 4-space indentation + trailing newline):

```json
[
    {
        "name": "0.13.dev0 (dev)",
        "version": "0.13.dev0",
        "url": "https://skrub-data.org/dev/"
    },
    {
        "name": "0.12.0 (stable)",
        "version": "0.12.0",
        "url": "https://skrub-data.org/stable/",
        "preferred": true
    },
    {
        "name": "0.11",
        "version": "0.11",
        "url": "https://skrub-data.org/0.11/"
    },
    ...
]
```

After a minor release `0.13.0` (`post-files 0.13.0`, default `max_archived=5`):

```json
[
    {
        "name": "0.14.dev0 (dev)",
        "version": "0.14.dev0",
        "url": "https://skrub-data.org/dev/"
    },
    {
        "name": "0.13.0 (stable)",
        "version": "0.13.0",
        "url": "https://skrub-data.org/stable/",
        "preferred": true
    },
    {
        "name": "0.12.0",
        "version": "0.12.0",
        "url": "https://skrub-data.org/0.12/"
    },
    {
        "name": "0.11",
        "version": "0.11",
        "url": "https://skrub-data.org/0.11/"
    },
    {
        "name": "0.10.1",
        "version": "0.10.1",
        "url": "https://skrub-data.org/0.10/"
    },
    {
        "name": "0.9",
        "version": "0.9",
        "url": "https://skrub-data.org/0.9/"
    },
    {
        "name": "0.8",
        "version": "0.8",
        "url": "https://skrub-data.org/0.8/"
    }
]
```

After a patch release `0.12.1` (`post-files 0.12.1`): only the stable entry
changes (`0.12.0` → `0.12.1`, name `0.12.1 (stable)`, URL still `/stable/`); the
dev entry and archived entries are untouched.

Rules:

- archived URL is `https://skrub-data.org/MAJOR.MINOR/` derived from the entry's
  `version`, while `"version"` keeps the full `X.Y.Z` so it matches
  `doc/conf.py`'s `version_match`;
- kept archived entries are preserved untouched (legacy names such as `0.11` with
  no patch component are not normalized);
- archived entries are capped to `max_archived` (default `5`, so `dev` + `stable`
  + last 5 archived = 7 entries); older entries beyond the cap are dropped from
  the bottom on minor releases;
- exactly one entry has `"preferred": true` (the `stable` entry);
- ordering is `dev`, `stable`, then archived newest-first;
- serialized with `indent=4` and a trailing newline to match `doc/version.json`
  and `pre-commit` (`end-of-file-fixer`).

---

## 6. Release notes (Step 3; social drafts deferred to Step 5)

Source: the released `CHANGES.rst` section only. Deterministic transformation,
no prose rewriting. Optional `release/highlights-X.Y.Z.md` is the only editorial
input.

### 6.1 GitHub Release body (`--format github`)

```markdown
# skrub 0.13.0

<highlights if provided, else "Includes N new features, M changes and K bugfixes.">

> [!WARNING]
> This minor release contains breaking changes and deprecations.
> Read "Breaking changes & deprecations" before upgrading.

## Breaking changes & deprecations
- Removed the deprecated `splitter` parameter of `DataOp.skb.train_test_split` ...
  ([#2364](...)) by [@Nour-Cheour](...)

## New features
- `SkrubLearner.with_sklearn_interface` allows wrapping ... ([#2372](...)) by [@jeromedockes](...)

## Changes
## Bugfixes

## Contributors
Thanks to [@jeromedockes](...), [@Jad-yehya](...), ...

## Installing
pip install --upgrade skrub==0.13.0

**Full changelog:** https://github.com/skrub-data/skrub/compare/0.12.0...0.13.0
```

For a patch, the warning block is replaced by:

```markdown
> [!NOTE]
> Bugfix release: no breaking changes by policy. Non-breaking additions are listed below.
```

Rules:

- section order from `CHANGES.rst`, except `Deprecations` is promoted to the top
  when non-empty (and only then);
- entries keep their text and structure (multi-line bullets, nested bullets, code
  literals); only RST role/link markup is rewritten;
- "Contributors" = unique `:user:` handles in order of first appearance, bots
  excluded; no network call required;
- previous tag inferred from the next version header in `CHANGES.rst` (stripping
  legacy `Release ` prefixes such as `Release 0.10.1`), or overridden with
  `--previous-tag`;
- empty sections are omitted (no empty headings).

### 6.2 RST → Markdown conversion

| RST | Markdown |
|---|---|
| `:pr:`2372`` | `[#2372](https://github.com/skrub-data/skrub/pull/2372)` |
| `:user:`Name <handle>`` / `:user:`handle`` | `[@handle](https://github.com/handle)` |
| `:meth:`, `:class:`, `:func:`, `:attr:`, `:mod:`, `:obj:` | `` `X` `` (strips leading `~pkg.mod.` shortening to `Class`; handles `text <target>` including line wraps) |
| `:ref:`text <target>`` | `text` |
| `` `text <https://...>`_ `` (including line-wrapped) | `[text](https://...)` |
| `` ``code`` `` | `` `code` `` |
| `.. code-block:: lang` | fenced code block |
| unknown role | kept verbatim and reported on stderr (fails non-zero with `--strict` in CI/tests) |

Required unit tests include line-wrapped `:meth:`.skb.train_test_split\n  <DataOp.skb.train_test_split>``,
`:class:`~skrub._check_input.CheckInputDataFrame``,
`:meth:`reference <SkrubLearner.with_sklearn_interface>``, and line-wrapped
external links.

---

## 7. Website `stable` symlink (Step 2)

`build_tools/circle/push_doc.sh` currently pushes docs for `main` → `dev/` and
`X.Y.X` → `X.Y/` and commits only `$dir`.

To automate the `stable` symlink safely:

1. Read `skrub/VERSION.txt` from the checked-out commit **before** `cd $HOME/$DOC_REPO`.
2. Only consider updating `stable` when `CIRCLE_BRANCH != "main"` **and**
   `VERSION.txt` strictly matches `^[0-9]+\.[0-9]+\.[0-9]+$` (so initial
   `0.13.dev0` pushes to `0.13.X` and RCs like `0.13.0rc1` never flip `stable`).
3. Compare `$dir` (e.g. `0.13`) against the existing symlink target `readlink stable`
   (e.g. `0.12`) as a `(MAJOR, MINOR)` integer tuple. Only update `stable` if
   `$dir > current_stable` (or `stable` does not exist) — so doc rebuilds or
   backport patches on older branches like `0.11.X` never downgrade `stable`.
4. Stage and commit both `$dir` and `stable` (`git add stable` + include `stable`
   in `git commit`), best-effort (log a warning if symlink update fails without
   failing doc deployment).

---

## 8. Publishing (Step 3)

### 8.1 Variant B — PyPI Trusted Publishing (recommended)

Pushing a tag matching `[0-9]*.[0-9]*.[0-9]*` runs `.github/workflows/release.yml`:

```yaml
on:
  push: {tags: ['[0-9]*.[0-9]*.[0-9]*']}
  workflow_dispatch: {}    # dispatch directly on the tag ref (github.ref_type == 'tag')
permissions: {contents: read}

jobs:
  validate:        # fetch-depth: 0; release check "$TAG" --stage release --on-tag --upstream-remote origin;
                   # verify tag commit is on origin/X.Y.X
  build:           # python -m build; twine check dist/*; upload dist artifact
  test-wheel:      # matrix ubuntu+macos, py311+py314; clean temp venv;
                   # pip install wheel pytest numpydoc pytest-xdist;
                   # pytest --pyargs skrub -n auto
  publish:         # needs [validate, build, test-wheel]
    environment: pypi          # required reviewer = the human gate
    permissions: {id-token: write}
    # pypa/gh-action-pypi-publish, attestations: true
  github-release:  # needs publish; contents: write;
                   # notes from `python build_tools/release.py notes "$TAG" --format github --strict`;
                   # passes `--prerelease` for non-final tags (rc/a/b)
```

Prerequisites (one-time, ~15 min):

1. PyPI → existing `skrub` project → *Manage → Publishing → Add a new publisher*
   (regular Trusted Publisher, since `skrub` already exists on PyPI; pending
   publisher only if configuring TestPyPI for a new name): owner `skrub-data`,
   repo `skrub`, workflow `release.yml`, environment `pypi`.
2. GitHub → *Settings → Environments → `pypi`*: required reviewer, restrict to
   tags matching `[0-9]*`, enable "prevent self-review" if ≥2 maintainers.
3. Optional TestPyPI environment (`testpypi`) for dry runs.
4. Tag ruleset restricting create/update/delete of `refs/tags/[0-9]*`.

Note on `test-wheel`: `skrub/tests/test_docstrings.py` has an unconditional
top-level `from numpydoc.validate import validate`, so `numpydoc` must be
installed alongside `pytest` in the clean wheel test environment.

### 8.2 Variant A — local `twine` (fallback if Trusted Publishing is blocked)

Local commands `release build`, `release test-wheel` (installing `pytest` +
`numpydoc` into a temp venv outside the checkout), `release upload --yes`, and
`release verify` with build/test markers, `HEAD == tag`, and hash verification.

---

## 9. Check catalogue

| Check | Severity | Stage | Step |
|---|---|---|---|
| Clean working tree (unless `--allow-dirty`) | error | `pre`, `release`, `post` | Step 1 |
| Target version syntax valid (`X.Y.Z`, optional pre-release) | error | `pre`, `release`, `post` | Step 1 |
| `VERSION.txt` matches stage expectation | error | `pre`, `release`, `post` | Step 1 |
| `CHANGES.rst` header state matches stage (`Ongoing Development` / `X.Y.Z`) | error | `pre`, `release`, `post` | Step 1 |
| `doc/version.json` structure, `preferred`, ordering, archive URLs, cap (`max_archived`) | error | `pre`, `release`, `post` | Step 1 |
| Patch contains non-empty `Deprecations` | error | `pre`, `release` | Step 1 |
| Patch contains `deprecated`/`removed`/`renamed`/`backwards incompatible`/`no longer supported` (any section) or `no longer` (`Changes`/`New Features`) | warning | `pre`, `release` | Step 1 |
| Patch contains non-empty `New Features` | warning | `pre`, `release` | Step 1 |
| `doc/CHANGES.rst` untouched by the release script | error (unit test) | tests | Step 1 |
| PR targeting `[0-9]*.[0-9]*.X` passes `release check --stage release` | error | CI `release-check.yml` | Step 2 |
| `dist/` contents match `VERSION.txt`/tag; wheel tests pass outside source tree | error | CI `release.yml` | Step 3 |
| Tag commit is on `origin/X.Y.X` | error | CI `release.yml` | Step 3 |
| Unknown RST roles in release notes (`--strict`) | error | CI / tests | Step 3 |
| `upstream` fetched, tag does not already exist | error | `prepare`, `tag` | Step 4 |
| Branch commit / `patch-id` / `Release-Prep` file-allow-list audit | error | `release` (Step 4) | Step 4 |

---

## 10. Incremental rollout steps

### Step 1 — Local file helpers, stage-aware `check`, unit tests (current)

Deliverables:

- `build_tools/_release/{version,changelog,version_json,checks}.py` (stdlib-only)
- `build_tools/release.py` with `check`, `prepare-files`, `post-files` (`--dry-run`)
- `build_tools/tests/` with fixtures (`.txt` files derived from `0.12.0`, `0.11.0`,
  `0.10.1`, `doc/version.json`) and negative tests for every check
- `.github/workflows/testing.yml`: add a single dedicated `test-build-tools` job
  running `pytest build_tools/tests` (never `pytest build_tools`, because
  `build_tools/generate_data_ops_stub.py` executes at import time under
  `--doctest-modules`)

Acceptance:

- `python build_tools/release.py check 0.12.0 --stage release` passes against the
  real `0.12.0` files;
- `prepare-files` and `post-files` produce clean `--dry-run` diffs matching the
  real `0.12.0` release and post-release edits (with `max_archived=5`);
- patch checks error on `Deprecations`, warn on `deprecated` / breaking wording
  (without false-positiving on `"no longer fails"` in `Bugfixes`), and warn on
  `New Features`;
- `pytest build_tools/tests` passes cleanly.

### Step 2 — PR guardrail, automatic `stable` symlink, updated `RELEASE_PROCESS.rst`

Deliverables:

- `.github/workflows/release-check.yml` triggered on PRs targeting
  `'[0-9]*.[0-9]*.X'` (GitHub Actions glob syntax, not regex)
- `build_tools/circle/push_doc.sh`: update `stable` symlink on final `X.Y.Z`
  releases when strictly newer than current `stable`, committing both `$dir` and
  `stable`
- `RELEASE_PROCESS.rst`: rewrite around Step 1's commands and drop manual symlink
  instructions
- Optional drive-by: remove the dead `if exist -f ./CHANGES.rst${TAGGED_MILESTONE:0:4}.rst`
  block in `.github/workflows/changelog.yml` (leftover from scikit-learn's
  per-version changelog files)

### Step 3 — GitHub release notes + CI wheel test & PyPI Trusted Publishing

Deliverables:

- `build_tools/_release/notes.py` (`release notes X.Y.Z --format github [--strict]`)
  + snapshot test on the real `0.12.0` section (including line-wrapped `:meth:`,
  `~` prefixes, `:attr:`/`:mod:`, double-backticks, and external links)
- `.github/workflows/release.yml` (`validate`, `build`, `test-wheel` with `pytest`
  + `numpydoc`, `publish` behind `pypi` approval gate, `github-release`)
- PyPI Trusted Publisher + GitHub `pypi` environment + tag ruleset setup notes

Acceptance: publish a pre-release (`0.13.0rc1` or TestPyPI) end-to-end from a tag;
verify hashes and `--prerelease` flag; verify tampered `VERSION.txt` fails before
upload.

### Step 4 — Git/PR orchestration & commit auditing

Deliverables:

- `build_tools/_release/gitops.py`: `prepare`, `post`, `tag` (`-s` default,
  `--no-sign` uses `-a`), `status` (PyPI + conda-forge)
- `check_branch_commits` with trailers (`Release-Prep`, `Release-Post`,
  `Release-Allow-Unmatched`), `Release-Prep` file allow-list, and `patch-id`
  equivalence
- Scratch-repo end-to-end tests with dummy `upstream`

### Step 5 — Deferred (when needed)

- `prepare patch --policy backport --cherry-pick SHA...` + `--continue` (and
  backport-aware `post patch` changelog movement)
- `release notes --format social` (Bluesky/LinkedIn/Discord with explicit
  deterministic shortening rules) + `announce-draft` CI job

---

## 11. Runbooks (Steps 1–2 workflow vs. full Step 4 workflow)

### 11.1 With Steps 1–2 (immediate simplified process, e.g. `0.13.0`)

1. `git fetch upstream && git checkout upstream/main`
2. `python build_tools/release.py check 0.13.0 --stage pre`
3. Create `0.13.X` at `upstream/main` (push or GitHub UI), create branch `release-0.13.0`
4. `python build_tools/release.py prepare-files 0.13.0 --dry-run` → review → re-run without `--dry-run`
5. `python build_tools/release.py check 0.13.0 --stage release --allow-dirty`
6. Commit, push `release-0.13.0`, open PR targeting `0.13.X`; wait for `release-check` + doc CI; rebase-merge (`push_doc.sh` deploys `0.13/` and updates `stable` → `0.13`)
7. Build, test wheel, upload, signed tag `0.13.0` (automated in Step 3)
8. On a new branch `post-0.13.0` from `upstream/main`:
   `python build_tools/release.py post-files 0.13.0 --dry-run` → re-run → `check 0.13.0 --stage post --allow-dirty` → commit & squash-merge PR to `main`

### 11.2 Target workflow after Step 4 (minor release `0.13.0`)

```shell
git fetch upstream
python build_tools/release.py check 0.13.0 --stage pre

# creates base branch 0.13.X + PR branch release-0.13.0
python build_tools/release.py prepare minor 0.13.0 --dry-run
python build_tools/release.py prepare minor 0.13.0 --push --open-pr
# -> after CI and review, rebase-merge the PR

python build_tools/release.py tag 0.13.0 --push
# -> approve the pypi environment in GitHub Actions
python build_tools/release.py status 0.13.0

python build_tools/release.py post minor 0.13.0 --push --open-pr
# -> squash-merge to main
```

---

## 12. Risks and mitigations

| Risk | Mitigation |
|---|---|
| `doc/version.json` 404 or formatting drift | `rotate_version_json` derives `/MAJOR.MINOR/` URLs, preserves legacy entries, caps at `max_archived=5`, formats with 4-space indent + trailing newline |
| Breaking change ships in a patch | `Deprecations` = error; `deprecated` + breaking wording = warning (`no longer` skipped in `Bugfixes`); `New Features` = warning |
| `push_doc.sh` downgrades `stable` on older release branch rebuild | Strict `X.Y.Z` check on `VERSION.txt` + `(MAJOR, MINOR)` tuple comparison against `readlink stable` |
| `pytest build_tools` executes `generate_data_ops_stub.py` | Always run `pytest build_tools/tests` in a dedicated lightweight CI job |
| `test-wheel` fails collecting `test_docstrings.py` | Install `pytest` and `numpydoc` in the clean wheel test env |
| Release branch drifts or PR gets squash-merged (Step 4) | `Release-Prep` file allow-list + `patch-id` audit in `release-check.yml` |
| `main` moves between branching `X.Y.X` and running `post` | `post` checks/warns if `main` moved past the fork point so unreleased entries aren't swept into `X.Y.Z` |
| Tag moved after release (Step 3) | Tag ruleset on `[0-9]*`; CI validates tag↔branch; PyPI rejects re-uploads |

---

## 13. Remaining decisions (for Steps 3–4)

1. **Publishing variant (Step 3)**: B (Trusted Publishing, recommended) vs. A (local `twine`).
2. **Highlights file (Step 3)**: optional checked-in `release/highlights-X.Y.Z.md` vs. purely derived notes.
3. **Tag signing (Step 4)**: keep `-s` default with `--no-sign` → `-a` (recommended yes).
4. **Tag prefix**: keep bare `0.13.0` (confirmed — `doc/conf.py` sets `binder_branch = release`).

---

## Appendix A — changelog headers

```
0.13.0
======

New Features
------------

Changes
-------

Bugfixes
--------

Deprecations
------------
```

`Ongoing Development` uses a `===================` underline (19 characters);
release headers generated by the tooling use an underline of exactly the
version's length. The parser also reads historical headers with mismatched
underline lengths (e.g. `0.11.0` with 19 `=`) or a `Release ` prefix (e.g.
`Release 0.10.1`), and never modifies sections below the released one.

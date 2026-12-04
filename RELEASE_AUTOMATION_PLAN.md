# Release automation plan

**Status:** draft, not implemented
**Date:** 2026-12-04
**Scope:** automate the mechanical parts of `RELEASE_PROCESS.rst`, keep every
state-changing action human-initiated, and design the branch policy so a future
cherry-pick (backport) release does not require reworking the tooling.

Current repository state used for the examples below (do not hardcode these):
`skrub/VERSION.txt` = `0.13.dev0`, latest release `0.12.0`, latest release line
`0.12.X`, active development line `main`.

---

## 1. Decisions already made

| # | Decision | Consequence |
|---|---|---|
| 1 | Human in the loop: every mutation is a local command a maintainer runs | No scheduled or auto-triggered workflows that push branches or upload. CI only validates and (variant B) publishes after an approval gate. |
| 2 | No backports for now | The default patch path is the **linear** mode: a release branch is `main` plus release commits. The label/cherry-pick machinery is not built yet. |
| 3 | Minors may contain breaking changes, patches must not | Patch releases may ship non-breaking additions and fixes from `main`. The only hard rule enforced is "no breaking changes in a patch". |
| 4 | Backport capability must remain reachable | `check` auto-detects **linear** vs **backport** mode and validates both. `prepare patch --policy backport` is specified here but implemented later. |
| 5 | Notes are derived deterministically from `CHANGES.rst` | No summarization. Optional human `--highlights` file is the only editorial input. Social posts are drafts, never posted. |
| 6 | Tags are signed locally | `release tag` uses `git tag -s`; no signing key material in CI. `--no-sign` escape hatch. |

Non-goals:

- no LLM-written release notes or blog posts;
- no automatic social posting, no automatic GitHub Discussion creation;
- no automatic PR merge, no automatic merge-mode toggling;
- no GPG key in CI secrets;
- no replacement of the conda-forge autotick bot;
- no changes to `skrub/VERSION.txt` as the single version source.

---

## 2. Current process mapped to automation

| `RELEASE_PROCESS.rst` step | Automation | Notes |
|---|---|---|
| Clean tree, up to date with upstream | `release check` | read-only, non-zero exit |
| Create `X.Y.X` branch, push, open PR | `release prepare minor` | push + `gh pr create` optional via `--open-pr` |
| `VERSION.txt` bump, changelog header, `version.json` rotation | core functions | pure, unit-tested |
| Post-release PR | `release post` | same edits, opposite direction |
| Build sdist+wheel, `twine check`, clean `dist/` | variant A: `release build`; variant B: CI `build` job | |
| Clean-env wheel install + `pytest --pyargs skrub` | variant A: `release test-wheel`; variant B: CI `test-wheel` job | temp venv outside the checkout |
| Enable rebase option, merge, disable | manual | documented; CI fails if the release PR was squashed |
| `twine upload` | variant A: `release upload`; variant B: CI `publish` after approval | |
| `git tag -s` + push | `release tag` | |
| Check PyPI | `release verify` (A) / `release status` (B) | |
| Website `stable` symlink | `push_doc.sh` | update only for final (non-`.dev`) versions |
| Conda-forge recipe | manual review of the autotick PR | recipe edit is usually bot-generated |
| Announcements | `release notes` drafts | human posts |
| Tag/VERSION/changelog consistency | `release check` + `release-check.yml` | currently unguarded |

---

## 3. Architecture

### 3.1 File map

Added:

```
build_tools/release.py                     # CLI entry point
build_tools/_release/__init__.py
build_tools/_release/version.py            # VERSION.txt, next_dev_version
build_tools/_release/changelog.py          # headers, collapse, section extraction
build_tools/_release/version_json.py       # rotation rules
build_tools/_release/checks.py             # invariants, mode dispatch, patch-id audit
build_tools/_release/notes.py              # RST -> Markdown, social drafts
build_tools/_release/gitops.py             # branch/tag/push/cherry-pick helpers
build_tools/tests/test_release_*.py
build_tools/tests/fixtures/                # CHANGES/version.json/VERSION fixtures
.github/workflows/release-check.yml
.github/workflows/release.yml              # variant B only
```

Modified:

```
RELEASE_PROCESS.rst                        # rewrite as command + review checklist
pyproject.toml                             # [tool.pixi.feature.release] + environment
.github/workflows/testing.yml              # add `pytest build_tools`
build_tools/circle/push_doc.sh             # stable symlink for final releases
```

Never written by the tooling: `doc/CHANGES.rst`, `doc/RELEASE_PROCESS.rst`,
`doc/CONTRIBUTING.rst` (build-time copies created by `doc/conf.py`).

### 3.2 CLI surface

```
release check     X.Y.Z
release prepare   minor X.Y.0 [--open-pr] [--dry-run]
release prepare   patch X.Y.Z [--policy linear|backport]
                              [--cherry-pick SHA...] [--open-pr] [--dry-run]
release post      minor X.Y.0 | patch X.Y.Z [--open-pr] [--dry-run]
release tag       X.Y.Z [--no-sign]
release notes     X.Y.Z --format github|social [--output PATH|-]
                              [--highlights PATH] [--previous-tag TAG]
release status    X.Y.Z
# variant A only
release build     X.Y.Z
release test-wheel X.Y.Z
release upload    X.Y.Z [--yes]
release verify    X.Y.Z
```

Common flags: `--dry-run`, `--no-push`, `--no-pr`, `--upstream-remote upstream`,
`--push-remote origin`, `--repo skrub-data/skrub`, `--verbose`.

Behavioural rules:

- `--dry-run` prints the planned commits and a unified diff, touches nothing.
- Every mutation is a separate commit; `--dry-run` output is the review artifact.
- On any failed check the command aborts **before** pushing.
- Commands are re-runnable: a partially applied prepare can be resumed after
  resolving a conflict (`--continue` for cherry-pick mode).

### 3.3 Core functions (pure, no network)

```python
# version.py
read_version(path) -> str
next_dev_version(version: str) -> str            # 0.13.0 -> 0.14.dev0
release_kind(version: str) -> Literal["minor", "patch"]

# changelog.py
release_section(text, version) -> str            # RST body of one release
rename_ongoing_header(text, version) -> str      # "Ongoing Development" -> version
insert_ongoing_header(text) -> str               # empty section at the top
previous_version(text, version) -> str           # for compare links
# version_json.py
rotate_version_json(data, version, kind) -> list
check_version_json(data, version, kind) -> list[str]

# notes.py
render_release_body(section_rst, version, prev, kind, highlights=None) -> str
render_social_drafts(...) -> dict[str, str]

# checks.py
check_release_state(paths, version, kind) -> list[Finding]
check_branch_commits(repo, base, main, version) -> ModeReport
```

`Finding` has `severity` (`error`/`warning`) and a message; the CLI exits
non-zero only on errors. Unit tests cover the pure functions with golden files;
`checks.py` gets scratch-repo tests.

---

## 4. Branch policy and mode dispatch

### 4.1 Modes

- **linear** (default, current policy): the release branch is `main` plus one
  release commit. All fixes ship because they are already on `main`.
- **backport** (implemented later): the release branch is `upstream/X.Y.X` plus
  selected cherry-picks plus one release commit. Used when a patch must exclude
  `main` content, or for security releases on an older line.

### 4.2 Auto-detection

`check_branch_commits` inspects `upstream/X.Y.X..HEAD`:

```
if upstream/main is an ancestor of HEAD:
    mode = "linear"
    non_prep = extra commits without a `Release-Prep: X.Y.Z` trailer
    error if non_prep is non-empty
    error if len(extra) != number of prep commits (main must contribute the rest)
else:
    mode = "backport"
    main_patch_ids = { patch_id(c) for c in upstream/X.Y.X..upstream/main }
    for c in extra:
        accept if trailer `Release-Prep: X.Y.Z`
        accept if patch_id(c) in main_patch_ids          # real equivalence check
        accept if sha(c) in commit-trailer `Release-Allow-Unmatched`
        else error "unaccounted commit on release branch"
```

Rationale: never trust the `(cherry picked from …)` trailer alone. A pick that
was adjusted to apply must still be validated; if it is genuinely not equivalent,
it needs an explicit, recorded justification.

### 4.3 Commit trailers (the only persistent state)

```
Release-Prep: 0.13.0                  # every script-generated release commit
Release-Post: 0.13.0                  # post-release commit on main
Release-Allow-Unmatched: <sha> ...    # escape hatch; lives in the release commit
```

There is no external state, label, or file to keep in sync. Everything a CI job
needs to reproduce a decision is in `git log`.

### 4.4 Changelog handling per mode

- **linear**: `main` already has a populated `Ongoing Development` section.
  Rename it in place to `X.Y.Z`. Nothing is filtered; this matches the policy
  that a patch ships everything non-breaking on `main`.
- **backport**: `upstream/X.Y.X` has no `Ongoing Development` section, so
  cherry-picked changelog hunks would conflict systematically. First insert an
  **empty** `Ongoing Development` header (prep commit), then cherry-pick, then
  rename to `X.Y.Z`. Because the section starts empty, only backported entries
  end up in it — no pruning pass needed.

### 4.5 Breaking-change guard for patches

For a patch release, `check` parses the version's changelog section and:

- **error** if the `Deprecations` section is non-empty;
- **warning** for entries matching `removed`, `renamed`, `no longer`,
  `no longer supported`, `backwards incompatible` (word match, shown for review);
- **warning** if `New Features` is non-empty ("non-breaking additions are
  allowed by policy; confirm intended").

The remediation for a patch that trips the error is explicit in the message:
release a minor instead, or switch to `--policy backport` and ship only fixes.

---

## 5. `version.json` rotation (confirmed against the current file)

Current:

```json
[
  {"name": "0.13.dev0 (dev)", "version": "0.13.dev0", "url": "https://skrub-data.org/dev/"},
  {"name": "0.12.0 (stable)", "version": "0.12.0", "url": "https://skrub-data.org/stable/", "preferred": true},
  {"name": "0.11", "version": "0.11", "url": "https://skrub-data.org/0.11/"},
  ...
]
```

After a minor release `0.13.0` (post-release PR on `main`):

```json
[
  {"name": "0.14.dev0 (dev)", "version": "0.14.dev0", "url": "https://skrub-data.org/dev/"},
  {"name": "0.13.0 (stable)", "version": "0.13.0", "url": "https://skrub-data.org/stable/", "preferred": true},
  {"name": "0.12.0", "version": "0.12.0", "url": "https://skrub-data.org/0.12/"},
  ...
]
```

After a patch release `0.12.1` (post-release PR on `main`): only the stable
entry changes (`0.12.0` → `0.12.1`, name `0.12.1 (stable)`, URL still
`/stable/`); the dev entry and the archive are untouched.

Rules:

- the archived URL is `/MAJOR.MINOR/` derived from the entry's `version`;
- existing entries are preserved byte-for-byte (legacy names such as `0.11`
  with no patch component must not be normalized);
- exactly one entry has `preferred: true`; the check verifies this;
- ordering is dev, stable, then archived newest-first.

---

## 6. Release notes

Source: the released `CHANGES.rst` section only. Deterministic transformation,
no prose rewriting. The only editorial input is an optional
`release/highlights-X.Y.Z.md` file (reviewed in the release PR).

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
- ...

## Changes
## Bugfixes

## Contributors
Thanks to [@jeromedockes](...), [@Jad-yehya](...), ...

## Installing
pip install --upgrade skrub==0.13.0

**Full changelog:** https://github.com/skrub-data/skrub/compare/0.12.0...0.13.0
```

For a patch the warning block is replaced by:

```markdown
> [!NOTE]
> Bugfix release: no breaking changes by policy. Non-breaking additions are listed below.
```

Rules:

- section order from `CHANGES.rst`, except `Deprecations` is promoted to the top
  when non-empty (and only then);
- entries keep their text and structure (multi-line bullets, nested bullets,
  code literals); only role markup is rewritten;
- "Contributors" = unique `:user:` handles in order of first appearance, bots
  excluded; no network call required;
- previous tag inferred from the next version header in `CHANGES.rst`, or
  overridden with `--previous-tag`;
- empty sections are omitted (no empty headings).

### 6.2 RST → Markdown conversion

| RST | Markdown |
|---|---|
| `:pr:`2372`` | `[#2372](https://github.com/skrub-data/skrub/pull/2372)` |
| `:user:`Name <handle>`` / `:user:`handle`` | `[@handle](https://github.com/handle)` |
| `:meth:`X.y``, `:class:`X``, `:func:`X``, `:obj:`X`` | `` `X` `` (code span; docs link only for an explicit whitelist) |
| `:ref:`text <target>`` | `text` |
| `.. code-block:: lang` | fenced code block |
| unknown role | kept verbatim **and** reported on stderr, so new roles are noticed |

Roles may span lines and contain nested angle brackets, e.g. the real 0.12.0
entry:

```
:meth:`.skb.train_test_split
  <DataOp.skb.train_test_split>`
```

This exact case is a required unit test; a naive regex fails it.

### 6.3 Social drafts (`--format social`)

- **Bluesky**: ≤300 characters, version + 1–2 headline items + docs link.
- **LinkedIn**: short paragraph, 3–4 bullets, changelog link.
- **Discord**: Markdown, ~10 lines, links included.
- Headline selection prefers `New Features` entries that mention public
  classes/functions; skips internal-only entries; caps at 4 bullets and prints
  the skipped entries for the human to override via `--highlights`.

Drafts are written to stdout / `--output` and, in variant B, uploaded as a
workflow artifact and printed in the job summary. Nothing is posted.

---

## 7. Publishing

Two variants. Everything above is shared; only this section differs.

### 7.1 Variant A — local `twine`

```
release tag 0.13.0            # signed tag on HEAD, push, assert tag == HEAD
release build 0.13.0          # rm -rf dist skrub.egg-info; python -m build;
                              # twine check dist/*; write dist/SHA256SUMS;
                              # assert dist-info version == VERSION.txt == tag
release test-wheel 0.13.0     # temp venv outside the checkout, install wheel,
                              # pytest --pyargs skrub; write a pass marker
release upload 0.13.0         # requires same-session build+test markers,
                              # prints files and hashes, needs --yes,
                              # twine upload dist/*
release verify 0.13.0         # poll PyPI JSON API, compare published sha256
                              # with dist/SHA256SUMS, print conda-forge status
```

Guards: no upload if `HEAD != tag`, if the tag is already on PyPI, if `dist/`
contains unexpected files, or if the build/test markers are missing. Credentials
come only from `~/.pypirc`/keyring using a project-scoped PyPI token.

- Setup: pixi `release` env + project-scoped token per releaser.
- Strength: smallest change, no PyPI/GitHub settings.
- Weakness: standing credential; published artifact is "what was in `dist/`",
  mitigated by markers and hash comparison but not proven.

### 7.2 Variant B — PyPI Trusted Publishing (recommended)

`release tag` pushes the tag; `.github/workflows/release.yml` runs:

```yaml
on:
  push: {tags: ['[0-9]*.[0-9]*.[0-9]*']}
  workflow_dispatch: {inputs: {tag: {required: true}}}
permissions: {contents: read}

jobs:
  validate:        # release check: tag == VERSION.txt, tag on upstream/X.Y.X,
                   # changelog header, version.json, mode dispatch
  build:           # python -m build; twine check dist/*; upload dist artifact
  test-wheel:      # matrix ubuntu+macos, py311+py314; clean temp venv;
                   # pip install wheel; pytest --pyargs skrub
  publish:         # needs [validate, build, test-wheel]
    environment: pypi          # required reviewer = the human gate
    permissions: {id-token: write}
    # pypa/gh-action-pypi-publish, attestations: true
  github-release:  # needs publish; contents: write;
                   # notes from `python build_tools/release.py notes "$TAG" --format github`
  announce-draft:  # uploads social drafts as an artifact + job summary
```

Prerequisites (one-time, ~15 min):

1. PyPI → *Publishing → Add trusted publisher* (pending publisher for the first
   run): owner `skrub-data`, repo `skrub`, workflow `release.yml`,
   environment `pypi`.
2. GitHub → *Settings → Environments → `pypi`*: required reviewer, restrict to
   tags matching `[0-9]*`, enable "prevent self-review" if there are ≥2
   maintainers.
3. Optional TestPyPI publisher for dry runs.
4. Tag ruleset restricting create/update/delete of `refs/tags/[0-9]*`.

- Strength: no standing secret; OIDC token is minutes-long and bound to
  repo+workflow+environment; published artifact == built artifact == tested
  artifact; PEP 740 attestations.
- Weakness: one-time settings; release day depends on CI and the approval queue.

### 7.3 Comparison

| | A (twine) | B (TP) |
|---|---|---|
| Setup | pixi env + token per releaser | PyPI publisher + `pypi` environment + ruleset |
| Secret | project-scoped token, long-lived | none |
| Human gate | `release upload --yes` locally | environment approval in Actions |
| Provenance | local `dist/` + hash comparison | CI-built/tested from tag + attestations |
| Failure modes | stale `dist/`, dirty tree, token scope | publisher/workflow drift, CI outage, approval forgotten |
| Recommendation | fallback if TP is blocked | **default** |

**Decision required before implementing Phase 3.**

---

## 8. Check catalogue

| Check | Severity | Where |
|---|---|---|
| Clean working tree | error | `check`, all mutating commands |
| `upstream` fetched, local branch not behind | warning/error | `prepare` |
| Tag does not already exist locally/remotely | error | `prepare`, `tag` |
| `VERSION.txt` == target version | error | `check`, `tag`, CI validate |
| `CHANGES.rst` has the `X.Y.Z` header | error | `check`, CI |
| No `Ongoing Development` header in a release commit | error | `check`, CI |
| `version.json`: exactly one `preferred`, dev entry newest, archive URLs | error | `check`, CI |
| Branch mode dispatch (§4.2) | error | `check`, CI |
| Patch contains deprecations | error | `check`, CI |
| Patch contains "removed"/"no longer" wording | warning | `check` |
| Patch contains new features | warning | `check` |
| Tag commit is on `upstream/X.Y.X` | error | CI validate (variant B) |
| Release PR was rebase-merged, not squashed | error (post-hoc) | CI / manual note |
| `dist/` contents match VERSION/tag | error | `release build` / CI build |
| Wheel install test passes outside the source tree | error | `release test-wheel` / CI |
| `doc/CHANGES.rst` untouched by the release script | error (unit test) | tests |

---

## 9. Phases

### PR 1 — core library, `check`, CI validation (no mutations)

Deliverables:

- `build_tools/_release/{version,changelog,version_json,checks}.py`
- `build_tools/release.py` with `check` only
- `build_tools/tests/` with fixtures, golden files, scratch-repo tests
- `.github/workflows/release-check.yml` (PRs to `[0-9]+.[0-9]+.X` and `*.*.*` tags)
- `.github/workflows/testing.yml`: add `pytest build_tools`
- pixi feature/environment skeleton

Acceptance:

- `release check 0.12.0` passes on `upstream/0.12.X` as of the 0.12.0 tag;
- fails on: tag/VERSION mismatch, `Ongoing Development` present, bad
  `version.json`, unaccounted commit on a branch, deprecations in a patch;
- mode dispatch unit-tested in both directions on scratch repos;
- the line-wrapped `:meth:` case from 0.12.0 is covered.

### PR 2 — prepare/post/tag, mode-dispatch plumbing

Deliverables:

- `prepare minor`, `prepare patch --policy linear`, `post`, `tag`
- `gitops.py`; trailers `Release-Prep`/`Release-Post`/`Release-Allow-Unmatched`
- `--dry-run` end-to-end test on a scratch clone with dummy `upstream`
- `pyproject.toml` pixi `release` environment (`build`, `twine`, `gh`)

Acceptance:

- dry-run is byte-identical to a manual replay of the 0.12.0 release commits;
- a second invocation after success is a no-op / clear error, never a duplicate
  commit;
- `prepare patch` on a `main` containing deprecations errors with the
  "release a minor or use `--policy backport`" message;
- nothing is pushed when `--no-push`.

**Backport mode itself is not implemented in this PR.** Only the checker
dispatch, flags, and changelog pre-insert helper exist (tested in isolation).

### PR 3A or 3B — publishing

- **3A**: `build`, `test-wheel`, `upload`, `verify`; local token docs.
- **3B**: `release.yml`, `validate`/`build`/`test-wheel`/`publish`/
  `github-release`/`announce-draft`; PyPI + environment + ruleset setup notes.

Acceptance (either): publish a pre-release (e.g. `0.13.0rc1`, or TestPyPI for
3B) end-to-end from the tag; verify hashes; verify that a tampered `VERSION.txt`
fails before upload.

### PR 4 — notes, docs, website symlink

Deliverables:

- `notes.py` + snapshot test on the real 0.12.0 section; social drafts
- `release status`
- `push_doc.sh`: update `stable` symlink for final versions, best-effort (a
  failure is logged but does not fail doc deployment)
- `RELEASE_PROCESS.rst` rewrite: commands, review checklist, mode policy,
  automation/manual table, conda-forge autotick, label convention reserved for
  backport mode
- optional drive-by: fix `if exist -f` in `.github/workflows/changelog.yml`
  (should be `[ -f ... ]`)

Acceptance: a maintainer who has never done a release can follow the doc with
only the documented commands; every manual step in the doc has a reason stated.

### Deferred (when the first backport is needed)

- `prepare patch --policy backport --cherry-pick SHA...` + `--continue`
- optional label convention `backport-X.Y` feeding `release backports X.Y.Z`
- no bot that cherry-picks on merge.

Estimated size: ~80 lines in `_release/` + tests, because mode dispatch,
patch-id auditing, trailers, and the changelog pre-insert are already done.

---

## 10. Testing strategy

- **Unit/golden**: pure functions against fixtures derived from real history
  (`0.12.0` minor, `0.10.1` patch whose header is `Release 0.10.1`, legacy
  `0.11` version.json entry).
- **Scratch-repo integration**: `tmp_path` + `git init` with a fake `upstream`;
  run the CLI end-to-end (`--no-push --no-pr`) for minor and patch; assert the
  resulting commits, messages, trailers, and diffs.
- **Negative tests**: every error in the check catalogue gets a test.
- **Notes snapshot**: exact output for the real 0.12.0 section, updated
  deliberately; plus a patch with an empty Deprecations section; plus an
  unknown-role fixture.
- **No-network tests**: `gh` and PyPI calls behind a thin interface with a fake
  in tests; integration with the real services only in `status`/`verify`.
- **CI**: `release-check.yml` runs on every PR to a release line so regressions
  are visible without cutting a release.

---

## 11. Runbooks

### 11.1 Minor release, linear mode (e.g. 0.13.0)

1. `release check 0.13.0`
2. `release prepare minor 0.13.0 --open-pr`; wait for doc CI; review changelog,
   examples, `version.json`; rebase-merge the PR (rebase mode enabled
   temporarily, as today).
3. `release tag 0.13.0`
4. Variant A: `release build` → `release test-wheel` → `release upload --yes` →
   `release verify`.
   Variant B: approve the `pypi` environment; CI publishes and creates the
   GitHub release.
5. `release prepare post minor 0.13.0 --open-pr`; squash-merge (bumps `main` to
   `0.14.dev0`).
6. `release status 0.13.0`; wait for the conda-forge autotick PR; review the
   diff against `pyproject.toml`; rerender; merge.
7. `release notes 0.13.0 --format social`; post manually.

### 11.2 Patch release, linear mode (e.g. 0.12.1)

1. `release check 0.12.1` — if it errors on deprecations, stop: either this is a
   minor, or you need backport mode (deferred, see §4.1).
2. `release prepare patch 0.12.1 --open-pr`; note that this ships everything
   non-breaking currently on `main`; review the changelog and the diff to confirm
   that is intended.
3. `release tag 0.12.1`; publish as in §11.1.
4. `release prepare post patch 0.12.1 --open-pr`; squash-merge (no `VERSION.txt`
   change on `main`; only changelog and `version.json` stable entry).
5. conda-forge + announcements as above.

### 11.3 Emergency backport release (deferred implementation)

1. `release prepare patch X.Y.Z --policy backport --cherry-pick SHA...`
2. resolve conflicts if any; `--continue`
3. `release check X.Y.Z` → backport mode: every non-prep commit must be
   patch-equivalent to a commit on `main`, or listed in
   `Release-Allow-Unmatched` with a documented reason.
4. Tag and publish unchanged.

---

## 12. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Release branch drifts from `main` (stray merge/pull) | mode dispatch fails on unaccounted commits; CI check on the release PR |
| Breaking change ships in a patch | deprecations in a patch = error; wording = warning; remediation printed |
| Stale `dist/` or wrong commit uploaded (A) | build/test markers, `HEAD == tag`, `dist/` allow-list, hash comparison with PyPI |
| Long-lived token leak (A) | project-scoped token, keyring only, no CI storage; B removes it |
| Tag moved after release | tag ruleset on `[0-9]*`; CI validates tag↔commit; PyPI rejects re-uploads |
| Post-release PR and release PR conflict on `version.json` | sequence them (merge release PR, tag, then merge post-release PR), as today |
| `push_doc.sh` symlink update fails after a successful release | best-effort: log and continue; fix the symlink manually |
| Notes regress silently | snapshot test on real sections; unknown roles reported and fail CI |
| Snapshot tests become noisy | snapshots updated only with intentional changelog/renderer changes |

---

## 13. Open questions

1. **Publishing variant**: A or B (recommended B).
2. **Highlights file**: checked-in `release/highlights-X.Y.Z.md` for minors, or
   purely derived notes? (recommended checked-in, optional)
3. **Signed tags**: keep `-s` as the default? (recommended yes, `--no-sign`
   escape)
4. **Patch policy wording**: confirm that non-breaking features in a patch are
   acceptable, so the "new features" check stays a warning and not an error.
5. **Tag prefix**: keep bare `0.13.0` (no `v`) to match existing tags? (yes)

---

## Appendix A — exact command sequence for the next minor

```shell
# preconditions
git fetch upstream
release check 0.13.0

# release branch
release prepare minor 0.13.0 --open-pr
# -> branch 0.13.X from upstream/main
# -> commit "Release 0.13.0" (Release-Prep: 0.13.0)
#    VERSION.txt 0.13.dev0 -> 0.13.0
#    CHANGES.rst "Ongoing Development" -> "0.13.0"
#    (version.json rotated in the post-release PR, not here)

# after CI and review, rebase-merge the PR, then
release tag 0.13.0

# publish (variant B)
# approve the pypi environment in the Actions run
release status 0.13.0

# post-release
release prepare post minor 0.13.0 --open-pr
# -> branch post-0.13.0 from upstream/main
# -> commit "Post-release 0.13.0" (Release-Post: 0.13.0)
#    VERSION.txt 0.13.0 -> 0.14.dev0
#    CHANGES.rst new empty "Ongoing Development"
#    version.json dev/stable/archive rotation
```

## Appendix B — commit message formats

```
Release 0.13.0

Release-Prep: 0.13.0
```

```
Post-release 0.13.0

Release-Post: 0.13.0
```

```
Release 0.12.1

Release-Prep: 0.12.1
Release-Allow-Unmatched: 4f2a1c9
```

## Appendix C — changelog headers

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
release headers use an underline of exactly the version's length. The tooling
must preserve the existing style and never touch sections below the released
one.

# AGENTS.md — working on the skrub codebase

skrub is a Python library for machine learning with dataframes: scikit-learn
compatible transformers for pandas and polars, plus Data Ops (a lazy graph that
records ordinary Python/dataframe/scikit-learn code and replays it leak-free).

This file is for contributors and coding agents working **on** skrub, not user
documentation. Read [CONTRIBUTING.rst](CONTRIBUTING.rst) for the full guide.

## Layout

- `skrub/` — package and tests (`skrub/tests/`).
- `skrub/_docs/` — **single source of truth** for guides, modules, examples
  and tutorials. `doc/` copies are generated at build time by `doc/conf.py`;
  never edit `doc/<copied>.rst`, `doc/guides/`, `doc/modules/`,
  `doc/tutorials/` or `doc/auto_*` by hand.
- `doc/` — Sphinx config, `api_reference.py`, templates. Generated API pages
  live in `doc/reference/generated/` (ignored).
- `skrub/_skills/` — Agent Skill for users, published with the docs.
- `CHANGES.rst` — release notes at repo root (canonical; copied into `doc/`).

## Commands (pixi)

Environments are declared in `pyproject.toml` (`[tool.pixi.*]`); use `-e dev`
locally, CI uses `ci-*`.

- All tests: `pixi run -e dev test` (docstring doctests run via addopts too).
- One file: `pixi run -e dev pytest skrub/tests/test_foo.py -v -k name`.
- User-guide + Agent Skill doctests: `pixi run -e dev test-user-guide`.
- Doctests in module docstrings: `pixi run -e dev test-docstrings`.
- Lint/format: `pixi run -e lint lint`, or `pre-commit run --files <paths>`.
- Docs: `pixi run -e doc build-doc-quick` (`build-doc` also builds plots).
- Data Op `.pyi` stub check: `pixi run -e check-pyi-diff check`. Run it when you
  add, rename or change a `DataOp` / `.skb` method; it regenerates
  `skrub/_data_ops/_data_ops.pyi` and diffs it.

## Conventions

- Numpydoc docstrings with `>>>` examples; they run in CI with
  `NORMALIZE_WHITESPACE` and `ELLIPSIS`.
- `FutureWarning` and `DeprecationWarning` are errors. Do not suppress without
  a targeted `filterwarnings` entry.
- Support both pandas and polars. Use the `df_module` fixture in
  `skrub/conftest.py` (parametrised over pandas numpy/nullable dtypes and
  polars) rather than importing pandas directly in tests. Use
  `skip_polars_installed_without_pyarrow` when pyarrow is required.
- Every user-visible change needs a `CHANGES.rst` entry under "Ongoing
  Development" with a `:pr:` number and `:user:` credit (copy the markup of
  nearby entries). CI (`changelog.yml`) checks this when tests change; a
  maintainer can add the `no changelog needed` label.
- Add or update a gallery example under `skrub/_docs/examples/` (and a guide
  when relevant) with each feature.

## AI usage policy

Read the full "Policy about AI usage in contributions" section of
[CONTRIBUTING.rst](CONTRIBUTING.rst). In short:

- AI-generated code is allowed, but "the contributor must be driving their
  agent and fully understand and be able to defend all the design decisions and
  implementation details."
- "PRs that are opened without prior agreement with the maintainers will be
  closed."
- Maintainers decide issue priority and assignment.

## Keeping the Agent Skill in sync

`skrub/_skills/skrub/` teaches coding agents to use skrub. If you add, rename,
deprecate or change public API, or move/rename a user-guide page, update the
skill **in the same PR**; `test_skills.py` and the user-guide doctests fail
otherwise.

- Keep it thin: guidance, mental models and pitfalls; link to docs rather than
  copying content.
- Examples are runnable doctests in fenced `pycon` blocks, with a blank line
  before the closing fence.
- Link docs as `https://skrub-data.org/stable/<docname>.html`; `test_skills.py`
  checks links, `skrub.<name>` references and frontmatter.
- The skill ships with the docs, not the wheel, so tests skip when
  `skrub/_skills/` is absent. Keep the `exclude` / `exclude-package-data`
  entries in `pyproject.toml` in place: `skrub/_skills` would otherwise be
  discovered as a namespace package and shipped.
- `doc/conf.py` copies the skill into `doc/_skills_extra/skills/` and builds
  `skrub.tar.gz` there for the one-line install shown in
  `skrub/_docs/agent_skills.rst`.

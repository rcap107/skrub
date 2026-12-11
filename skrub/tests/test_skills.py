"""Tests for the Agent Skill published with the documentation.

The skill lives in ``skrub/_skills/<name>/`` (``SKILL.md`` plus optional
``references/*.md``). It is published with the docs but not shipped in the
wheel, so these tests are skipped when the directory is absent (for example
when running against an installed wheel).

Keeping the skill honest is otherwise a manual job: these tests flag stale
frontmatter, broken documentation links, broken relative links, and references
to API names that no longer exist.
"""

import importlib
import re
from pathlib import Path

import pytest

import skrub

SKILLS_DIR = Path(skrub.__file__).parent / "_skills"

if not SKILLS_DIR.is_dir():
    pytest.skip(
        "Agent skill not available (skrub/_skills is not shipped in the wheel)",
        allow_module_level=True,
    )

DOCS_DIR = Path(skrub.__file__).parent / "_docs"

SKILL_FILES = sorted(SKILLS_DIR.glob("*/SKILL.md"))
MARKDOWN_FILES = sorted(SKILLS_DIR.rglob("*.md"))

DOC_URL_PREFIX = "https://skrub-data.org/stable/"
URL_RE = re.compile(r"https?://[^\s)>\]`]+")
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

# ``skrub.<name>`` in prose or code. The negative lookbehind avoids matching
# inside longer dotted paths (and URLs, which are stripped beforehand). The
# trailing ``(?:\.[A-Za-z_]\w*)*`` means we resolve as deep as the reference
# goes; every prefix must be importable/getattr-able.
SKRUB_NAME_RE = re.compile(
    r"(?<![\w./-])skrub\.([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_]\w*)*)"
)
SKB_METHOD_RE = re.compile(r"\.skb\.([A-Za-z_]\w*)")


def parse_frontmatter(text):
    """Minimal YAML frontmatter parser.

    We do not depend on PyYAML. Only the constructs used by the skill are
    supported: ``key: value`` pairs and indented folded (``>``) or literal
    (``|``) blocks. Returns an empty dict when there is no leading ``---``
    block.
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}

    end = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            end = index
            break
    if end is None:
        return {}

    frontmatter = {}
    key_re = re.compile(r"^([A-Za-z0-9_-]+):\s*(.*)$")
    index = 1
    while index < end:
        match = key_re.match(lines[index])
        if match is None:
            index += 1
            continue
        key, value = match.group(1), match.group(2)
        if value in (">", "|", ">-", "|-"):
            block = []
            index += 1
            while index < end and (
                not lines[index].strip() or lines[index][:1] in (" ", "\t")
            ):
                block.append(lines[index].strip())
                index += 1
            separator = "\n" if value.startswith("|") else " "
            frontmatter[key] = separator.join(part for part in block if part)
        else:
            frontmatter[key] = value.strip()
            index += 1
    return frontmatter


def resolve_dotted(dotted):
    """Resolve ``skrub.a.b.c`` by importing the root and walking attributes."""
    parts = dotted.split(".")
    obj = importlib.import_module(parts[0])
    consumed = parts[0]
    for part in parts[1:]:
        try:
            obj = getattr(obj, part)
        except AttributeError:
            # Submodules such as ``skrub.datasets`` are not always set as
            # attributes of their parent, so import them explicitly rather than
            # relying on import side effects.
            try:
                obj = importlib.import_module(f"{consumed}.{part}")
            except ImportError:
                raise AttributeError(
                    f"'{consumed}' has no attribute '{part}'"
                ) from None
        consumed += "." + part
    return obj


def _strip_html_suffix(value):
    return value[: -len(".html")] if value.endswith(".html") else value


def check_docs_url(url, docs_dir):
    """Return a reason string if a skrub docs URL does not resolve, else None."""
    if not url.startswith(DOC_URL_PREFIX):
        return None

    rest = url[len(DOC_URL_PREFIX) :]
    path, _, _anchor = rest.partition("#")

    if path == "llms.txt":
        return None
    # Template mention such as ``_sources/<docname>.md``.
    if path.startswith("_sources/"):
        return None
    # Every remaining documentation URL must point to a rendered HTML page.
    if not path.endswith(".html"):
        return f"unrecognised documentation URL {url!r}"

    if path.startswith("auto_examples/"):
        name = _strip_html_suffix(path[len("auto_examples/") :])
        target = docs_dir / "examples" / (name + ".py")
        return None if target.exists() else f"missing example file {target}"

    if path.startswith("auto_tutorials/"):
        name = _strip_html_suffix(path[len("auto_tutorials/") :])
        target = docs_dir / "tutorials" / (name + ".py")
        return None if target.exists() else f"missing tutorial file {target}"

    if path.startswith("reference/generated/skrub."):
        dotted = _strip_html_suffix(path[len("reference/generated/") :])
        try:
            resolve_dotted(dotted)
        except AttributeError as exc:
            return str(exc)
        return None

    docname = _strip_html_suffix(path)
    target = docs_dir / (docname + ".rst")
    return None if target.exists() else f"missing doc source {target}"


def find_bad_docs_links(text, docs_dir):
    """Return ``(url, reason)`` pairs for every broken skrub docs URL in text."""
    bad = []
    for raw_url in URL_RE.findall(text):
        url = raw_url.rstrip(".,;:")
        reason = check_docs_url(url, docs_dir)
        if reason is not None:
            bad.append((url, reason))
    return bad


def find_bad_relative_links(text, base_dir):
    """Return markdown link targets that do not exist relative to ``base_dir``."""
    bad = []
    for target in MD_LINK_RE.findall(text):
        target = target.strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target = target.partition("#")[0]
        if not target:
            continue
        if not (base_dir / target).exists():
            bad.append(target)
    return bad


def find_bad_api_names(text):
    """Return ``(name, reason)`` pairs for ``skrub.<name>`` references that fail."""
    # Strip URLs so that generated-doc paths are not mistaken for API names.
    text = URL_RE.sub("", text)
    bad = []
    for match in SKRUB_NAME_RE.finditer(text):
        name = "skrub." + match.group(1)
        try:
            resolve_dotted(name)
        except AttributeError as exc:
            bad.append((name, str(exc)))
    return bad


def find_bad_skb_methods(text):
    """Return ``.skb.<method>`` names that are not on the skb accessor class."""
    namespace = skrub.DataOp.skb
    return [
        method
        for method in SKB_METHOD_RE.findall(text)
        if not hasattr(namespace, method)
    ]


def test_skill_files_are_found():
    assert SKILL_FILES, f"no SKILL.md found under {SKILLS_DIR}"


@pytest.mark.parametrize("skill_file", SKILL_FILES, ids=lambda p: p.parent.name)
def test_frontmatter_name(skill_file):
    text = skill_file.read_text(encoding="utf-8")
    assert text.startswith("---"), f"{skill_file}: missing frontmatter"
    frontmatter = parse_frontmatter(text)
    assert frontmatter, f"{skill_file}: could not parse frontmatter"

    name = frontmatter.get("name")
    assert name, f"{skill_file}: missing 'name'"
    assert name == skill_file.parent.name, (
        f"{skill_file}: frontmatter name {name!r} does not match "
        f"directory {skill_file.parent.name!r}"
    )
    assert len(name) <= 64, f"{skill_file}: name longer than 64 characters"
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name), (
        f"{skill_file}: name {name!r} must be lowercase letters, digits and "
        "single hyphens"
    )


@pytest.mark.parametrize("skill_file", SKILL_FILES, ids=lambda p: p.parent.name)
def test_frontmatter_description(skill_file):
    frontmatter = parse_frontmatter(skill_file.read_text(encoding="utf-8"))
    description = frontmatter.get("description")
    assert description, f"{skill_file}: missing or empty 'description'"
    assert len(description) <= 1024, (
        f"{skill_file}: description longer than 1024 characters"
    )


@pytest.mark.parametrize("md_file", MARKDOWN_FILES, ids=lambda p: p.name)
def test_docs_links_resolve(md_file):
    text = md_file.read_text(encoding="utf-8")
    bad = find_bad_docs_links(text, DOCS_DIR)
    assert not bad, f"{md_file}: broken documentation link(s):\n" + "\n".join(
        f"  {url}: {reason}" for url, reason in bad
    )


@pytest.mark.parametrize("md_file", MARKDOWN_FILES, ids=lambda p: p.name)
def test_relative_links_resolve(md_file):
    text = md_file.read_text(encoding="utf-8")
    bad = find_bad_relative_links(text, md_file.parent)
    assert not bad, f"{md_file}: missing relative link target(s): {bad}"


@pytest.mark.parametrize("md_file", MARKDOWN_FILES, ids=lambda p: p.name)
def test_api_names_resolve(md_file):
    text = md_file.read_text(encoding="utf-8")
    bad = find_bad_api_names(text)
    assert not bad, f"{md_file}: unknown skrub API reference(s):\n" + "\n".join(
        f"  {name}: {reason}" for name, reason in bad
    )


@pytest.mark.parametrize("md_file", MARKDOWN_FILES, ids=lambda p: p.name)
def test_skb_methods_resolve(md_file):
    text = md_file.read_text(encoding="utf-8")
    bad = find_bad_skb_methods(text)
    assert not bad, f"{md_file}: unknown .skb method(s): {bad}"


# Negative tests check that the helpers actually flag stale content, so the
# suite would fail if a future edit breaks the skill.


def test_bad_api_name_is_reported():
    bad = find_bad_api_names("Use `skrub.NotAThing` for this.")
    assert [name for name, _ in bad] == ["skrub.NotAThing"]


def test_bad_skb_method_is_reported():
    assert find_bad_skb_methods("call `.skb.not_a_method()`") == ["not_a_method"]


def test_bad_docs_link_is_reported():
    bad = find_bad_docs_links(
        "See https://skrub-data.org/stable/no_such_page.html", DOCS_DIR
    )
    assert [url for url, _ in bad] == [
        "https://skrub-data.org/stable/no_such_page.html"
    ]


def test_missing_html_suffix_is_reported():
    bad = find_bad_docs_links(
        "See https://skrub-data.org/stable/reference/generated/skrub.TableReport",
        DOCS_DIR,
    )
    assert [url for url, _ in bad] == [
        "https://skrub-data.org/stable/reference/generated/skrub.TableReport"
    ]


def test_bad_generated_api_link_is_reported():
    bad = find_bad_docs_links(
        "See https://skrub-data.org/stable/reference/generated/skrub.NotAThing.html",
        DOCS_DIR,
    )
    assert len(bad) == 1


def test_bad_relative_link_is_reported():
    assert find_bad_relative_links("[x](does-not-exist.md)", SKILLS_DIR) == [
        "does-not-exist.md"
    ]


def test_valid_snippets_pass():
    text = (
        "`skrub.DataOp.skb.apply` and `skrub.selectors.numeric` "
        "see https://skrub-data.org/stable/reference/generated/"
        "skrub.DataOp.skb.apply.html and "
        "https://skrub-data.org/stable/llms.txt"
    )
    assert find_bad_api_names(text) == []
    assert find_bad_docs_links(text, DOCS_DIR) == []
    assert find_bad_skb_methods(text) == []

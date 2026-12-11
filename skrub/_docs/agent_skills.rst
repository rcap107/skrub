.. _agent_skills:

Using skrub with AI agents
==========================

Coding agents such as Claude Code, OpenCode, and Codex can use skrub more
reliably when they are given an *Agent Skill*: a folder containing a
``SKILL.md`` file (and usually some extra reference files) that the agent
loads on demand when a task is relevant.

skrub publishes such a skill together with its documentation. The skill is
written for the exact version of the docs you are reading, so its instructions
and examples match the code that is documented here.

The skill files
---------------

The skill lives in a ``skrub`` folder. Its entry point is:

- `SKILL.md <skills/skrub/SKILL.md>`_: a short guide that explains when to use
  skrub and links to its reference files (exploring data with
  :class:`~skrub.TableReport`, cleaning and encoding, selectors, joining, Data
  Ops, tuning, and common pitfalls), which the agent loads only when they are
  relevant.

Installing the skill manually
-----------------------------

Agents look for skills in a few standard places. Depending on your agent,
unpack the ``skrub`` folder into one of these directories, either in your
project or in your home directory:

- ``.agents/skills/skrub/``
- ``.claude/skills/skrub/``
- ``.opencode/skills/skrub/``

The following snippet downloads the skill into ``.agents/skills/skrub/``:

.. code-block:: bash

   mkdir -p .agents/skills
   curl -fsSL https://skrub-data.org/stable/skills/skrub.tar.gz | tar -xz -C .agents/skills

Swap ``.agents/skills`` for ``.claude/skills`` or ``.opencode/skills`` if your
agent uses a different folder, and ``stable`` for ``dev`` (the development
version) or a specific version if you need another one. The tarball is also
available at `skills/skrub.tar.gz <skills/skrub.tar.gz>`_ and listed in
``llms.txt``.

After that, the agent can load the skill when it works on a task that involves
skrub. Refer to your agent's documentation for how to enable skills.

Other machine-readable documentation
------------------------------------

- ``llms.txt`` at the root of the documentation site lists the documentation
  pages and the skill files in a compact form.
- Markdown versions of the documentation pages are available under
  ``_sources/<page>.md``; for example, this page is also available as
  ``_sources/agent_skills.md``.

A word of caution
-----------------

Agent skills help, but they do not make agents infallible. Agents can still
produce code that looks plausible but is wrong, or that uses an outdated
version of the library. Always review the code that an agent generates before
you rely on it.

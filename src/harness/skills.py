"""Skills: instructions the agent loads when a task calls for them.

A skill is a SKILL.md file: YAML front matter with `name` and `description`, then
markdown instructions.

    ---
    name: release-notes
    description: Write release notes from merged pull requests. Use when asked for a changelog.
    ---
    1. List the pull requests merged since the last tag...

Two sources:
- shared: `<skills.dir>/<name>/SKILL.md` in the repo, loaded at startup, for everyone.
- own: added by a user through the API (`user_skills` table), visible only to them.
  A user can't reuse a shared skill's name.

Progressive disclosure: each run lists only the names and descriptions of the user's
skills in the system prompt, plus one tool, `skills.load_skill`, that returns a
skill's full instructions. The model loads a skill when a task matches it, so long
skills cost tokens only when used. The tool reads nothing but the user's own skill
set, so the policy gate always allows it (`RegisteredTool.builtin`); it is still
checked, can still match approval patterns, and is audited like any tool.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import yaml
from langchain_core.tools import StructuredTool
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from harness.config import SkillsConfig
from harness.storage import UserSkill
from harness.tools.registry import RegisteredTool, register

log = logging.getLogger(__name__)

SERVER = "skills"  # reserved: no MCP server may use this name
NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
MAX_NAME = 64
MAX_DESCRIPTION = 1024
FRONT_MATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)(.*)\Z", re.DOTALL)


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str
    source: str  # "shared" or "own"
    content: str  # the SKILL.md as written


def parse_skill(content: str, *, source: str, max_bytes: int) -> Skill:
    """Parse and validate a SKILL.md. Raises ValueError with a message for the user."""
    if len(content.encode()) > max_bytes:
        raise ValueError(f"skill is larger than {max_bytes} bytes")
    match = FRONT_MATTER.match(content)
    if not match:
        raise ValueError("SKILL.md must start with front matter between '---' lines")
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"front matter is not valid YAML: {exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError("front matter must be a mapping with name and description")
    name, description = meta.get("name"), meta.get("description")
    if not isinstance(name, str) or not NAME.match(name) or len(name) > MAX_NAME:
        raise ValueError(
            f"name must be lowercase letters, digits and hyphens, at most {MAX_NAME} characters"
        )
    if not isinstance(description, str) or not description.strip():
        raise ValueError("description is required: say what the skill does and when to use it")
    if len(description) > MAX_DESCRIPTION:
        raise ValueError(f"description is longer than {MAX_DESCRIPTION} characters")
    body = match.group(2).strip()
    if not body:
        raise ValueError("the skill has no instructions after the front matter")
    return Skill(
        name=name, description=description.strip(), body=body, source=source, content=content
    )


def load_shared(directory: Path, *, max_bytes: int) -> dict[str, Skill]:
    """Load `<directory>/<name>/SKILL.md`. A bad file is logged and skipped."""
    skills: dict[str, Skill] = {}
    if not directory.is_dir():
        return skills
    for path in sorted(directory.glob("*/SKILL.md")):
        try:
            skill = parse_skill(path.read_text(), source="shared", max_bytes=max_bytes)
        except (ValueError, OSError) as exc:
            log.warning("skipping skill %s: %s", path, exc)
            continue
        if skill.name != path.parent.name:
            log.warning("skipping skill %s: name %r must match its folder", path, skill.name)
            continue
        skills[skill.name] = skill
    return skills


def skills_prompt(skills: dict[str, Skill]) -> str:
    """The system-prompt section that lists a run's skills (empty if there are none)."""
    if not skills:
        return ""
    lines = "\n".join(f"- {s.name}: {s.description}" for s in skills.values())
    return (
        "\n\n## Skills\n"
        f"Skills hold instructions for particular tasks. When a task matches a skill's "
        f"description, call {SERVER}__load_skill with its name before you start, then "
        f"follow what it says.\n{lines}"
    )


def skill_tool(skills: dict[str, Skill]) -> RegisteredTool:
    """`skills.load_skill` for one run, closed over that run's skills."""

    async def load_skill(name: str) -> str:
        skill = skills.get(name)
        if skill is None:
            return f"no skill named {name!r}; available: {', '.join(sorted(skills)) or 'none'}"
        return f"# Skill: {skill.name}\n\n{skill.body}"

    tool = StructuredTool.from_function(
        coroutine=load_skill,
        name="load_skill",
        description="Load the full instructions of one of your skills, by name.",
    )
    return register(SERVER, tool, builtin=True)


class SkillStore:
    """Shared skills from disk plus each user's own, resolved per run."""

    def __init__(self, cfg: SkillsConfig, sessionmaker: async_sessionmaker[AsyncSession]):
        self.cfg = cfg
        self.sessionmaker = sessionmaker
        self.shared = load_shared(Path(cfg.dir), max_bytes=cfg.max_bytes) if cfg.enabled else {}

    def parse(self, content: str) -> Skill:
        return parse_skill(content, source="own", max_bytes=self.cfg.max_bytes)

    async def skills_for(self, user_id: UUID) -> dict[str, Skill]:
        """The skills a run may use: shared, plus the user's own enabled ones."""
        if not self.cfg.enabled:
            return {}
        skills = dict(self.shared)
        if not self.cfg.user_skills:
            return skills
        async with self.sessionmaker() as db:
            rows = await db.scalars(
                select(UserSkill).where(UserSkill.user_id == user_id, UserSkill.enabled)
            )
            for row in rows:
                if row.name in self.shared:
                    continue  # refused on save; skip if the shared one appeared later
                try:
                    skills[row.name] = self.parse(row.content)
                except ValueError as exc:  # e.g. a limit lowered since it was saved
                    log.warning("skipping skill %s of user %s: %s", row.name, user_id, exc)
        return skills

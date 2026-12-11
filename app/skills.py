"""Skills: markdown instructions with optional YAML frontmatter, invoked in chat as /slug.

    ---
    description: Quiz me, never give the answer first
    model: <model name>
    collections: [ML1]
    tags: [exam]
    params:
      temperature: 0.3
      think: true
      rag: false      # library on/off while active
    ---
    You are a strict tutor...
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .db import Database

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
RESERVED = {"off"}
PARAMS = {"temperature": float, "top_p": float, "num_ctx": int, "top_k": int, "cutoff": float,
          "think": bool, "rag": bool}
FM_KEYS = {"name", "description", "model", "collections", "tags", "params"}
_FM = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.S)

TEMPLATE = """---
description: One line on what this skill does
collections: []
tags: []
params:
  temperature: 0.7
  # rag: false    # true/false: library on/off while active
  # think: true
---
Write the instructions here. They are added to the system prompt while the skill is active.
"""


class SkillError(Exception):
    pass


@dataclass
class Skill:
    slug: str
    body: str
    description: str = ""
    collections: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    model: str = ""  # switch the chat to this Ollama model while active
    name: str = ""  # optional frontmatter name, used as slug on upload


def _str_list(fm: dict, key: str) -> list[str]:
    v = fm.get(key) or []
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list) or not all(isinstance(x, (str, int, float)) for x in v):
        raise SkillError(f"'{key}' must be a list of strings")
    return [str(x).strip() for x in v if str(x).strip()]


def parse(content: str) -> Skill:
    """Parse and validate skill markdown. Slug is filled in by the caller."""
    content = content.replace("\r\n", "\n")
    fm: dict = {}
    body = content
    m = _FM.match(content)
    if m:
        try:
            fm = yaml.safe_load(m.group(1)) or {}
        except yaml.YAMLError as e:
            raise SkillError(f"frontmatter is not valid YAML: {e}") from None
        if not isinstance(fm, dict):
            raise SkillError("frontmatter must be key: value pairs")
        body = content[m.end():]
    elif content.startswith("---"):
        raise SkillError("frontmatter starts with --- but has no closing ---")

    unknown = set(fm) - FM_KEYS
    if unknown:
        raise SkillError(f"unknown frontmatter keys: {', '.join(sorted(unknown))}")
    body = body.strip()
    if not body:
        raise SkillError("instructions (text after the frontmatter) are required")

    raw_params = fm.get("params") or {}
    if not isinstance(raw_params, dict):
        raise SkillError("'params' must be key: value pairs")
    params = {}
    for k, v in raw_params.items():
        if k not in PARAMS:
            raise SkillError(f"unknown param '{k}' (allowed: {', '.join(PARAMS)})")
        if PARAMS[k] is bool:
            if not isinstance(v, bool):
                raise SkillError(f"param '{k}' must be true or false")
            params[k] = v
            continue
        if isinstance(v, bool):
            raise SkillError(f"param '{k}' must be a number")
        try:
            params[k] = PARAMS[k](v)
        except (TypeError, ValueError):
            raise SkillError(f"param '{k}' must be a number") from None

    return Skill(
        slug="",
        body=body,
        description=str(fm.get("description") or "").strip(),
        collections=_str_list(fm, "collections"),
        tags=[t.lower() for t in _str_list(fm, "tags")],
        params=params,
        model=str(fm.get("model") or "").strip(),
        name=str(fm.get("name") or "").strip(),
    )


def slugify(text: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9-]", "-", text.strip().lower())).strip("-")[:40]


def check_slug(slug: str) -> str:
    if not SLUG_RE.match(slug):
        raise SkillError("command must be lowercase letters, digits and dashes (max 40), e.g. exam-prep")
    if slug in RESERVED:
        raise SkillError(f"/{slug} is reserved")
    return slug


class Skills:
    def __init__(self, db: Database):
        self.db = db

    def all(self) -> list[tuple[dict, Skill | None, str]]:
        """Rows with their parsed skill (or the parse error, if the stored text is broken)."""
        out = []
        for row in self.db.all("SELECT * FROM skills ORDER BY slug"):
            try:
                out.append((row, parse(row["content"]), ""))
            except SkillError as e:
                out.append((row, None, str(e)))
        return out

    def get(self, skill_id: int):
        row = self.db.one("SELECT * FROM skills WHERE id=?", skill_id)
        if row is None:
            raise SkillError("skill not found")
        return row

    def save(self, skill_id: int | None, slug: str, content: str) -> int:
        slug = check_slug(slug.strip().lstrip("/"))
        parse(content)
        clash = self.db.one("SELECT id FROM skills WHERE slug=?", slug)
        if clash and clash["id"] != skill_id:
            raise SkillError(f"/{slug} already exists")
        if skill_id is None:
            return self.db.run("INSERT INTO skills(slug, content) VALUES (?, ?)", slug, content)
        self.get(skill_id)
        self.db.run(
            "UPDATE skills SET slug=?, content=?, updated_at=datetime('now') WHERE id=?",
            slug, content, skill_id,
        )
        return skill_id

    def upload(self, filename: str, data: bytes) -> int:
        if Path(filename).suffix.lower() not in (".md", ".markdown"):
            raise SkillError("skills must be .md files")
        try:
            content = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise SkillError("file is not valid UTF-8") from None
        skill = parse(content)
        return self.save(None, slugify(skill.name or Path(filename).stem), content)

    def delete(self, skill_id: int) -> None:
        self.get(skill_id)
        self.db.run("DELETE FROM skills WHERE id=?", skill_id)

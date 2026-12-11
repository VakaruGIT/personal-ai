import pytest

from app.db import Database
from app.skills import TEMPLATE, SkillError, Skills, parse

GOOD = """---
description: Quiz me
collections: [ML1]
tags: [Exam]
params:
  temperature: 0.3
  num_ctx: 4096
---
Ask one question at a time.
"""


def test_parse_full():
    s = parse(GOOD)
    assert s.description == "Quiz me"
    assert s.collections == ["ML1"]
    assert s.tags == ["exam"]
    assert s.params == {"temperature": 0.3, "num_ctx": 4096}
    assert s.body == "Ask one question at a time."


def test_parse_no_frontmatter():
    assert parse("just instructions").body == "just instructions"


def test_template_is_valid():
    parse(TEMPLATE)


@pytest.mark.parametrize("bad, msg", [
    ("---\ndescription: x\n---\n", "required"),
    ("---\nfoo: 1\n---\nbody", "unknown frontmatter"),
    ("---\nparams:\n  seed: 1\n---\nbody", "unknown param"),
    ("---\nparams:\n  temperature: hot\n---\nbody", "number"),
    ("---\n: : :\n---\nbody", "YAML"),
    ("---\ndescription: x\nbody", "closing"),
])
def test_parse_errors(bad, msg):
    with pytest.raises(SkillError, match=msg):
        parse(bad)


def test_store_crud(tmp_path):
    skills = Skills(Database(tmp_path / "db"))
    sid = skills.save(None, "/exam", GOOD)
    assert skills.get(sid)["slug"] == "exam"
    with pytest.raises(SkillError, match="already exists"):
        skills.save(None, "exam", GOOD)
    with pytest.raises(SkillError, match="reserved"):
        skills.save(None, "off", GOOD)
    with pytest.raises(SkillError, match="lowercase"):
        skills.save(None, "Exam Prep", GOOD)
    up = skills.upload("Linux Helper.md", b"be terse")
    assert skills.get(up)["slug"] == "linux-helper"
    named = skills.upload("x.md", b"---\nname: tutor\n---\nteach")
    assert skills.get(named)["slug"] == "tutor"
    skills.delete(sid)
    assert len(skills.all()) == 2

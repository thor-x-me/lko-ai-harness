"""Skills: parsing, the shared directory, a run that loads one, and the API."""

import uuid

import httpx
import pytest
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import delete, select

from harness.agent import AgentRuntime, build_graph
from harness.api.app import app
from harness.bootstrap import Harness
from harness.config import AgentConfig, HarnessConfig, SkillsConfig
from harness.db import SessionLocal
from harness.identity import Identity, current_identity
from harness.policy import PolicyGate
from harness.skills import SkillStore, load_shared, parse_skill
from harness.storage import AuditLog, User
from harness.tools import ToolRegistry
from tests.test_agent import ScriptedRouter


def skill_md(name="release-notes", description="Write release notes.", body="1. List PRs."):
    return f"---\nname: {name}\ndescription: {description}\n---\n{body}\n"


def load(skill: str) -> AIMessage:
    """The model asking for skills.load_skill (call() can't: its own first arg is `name`)."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "skills__load_skill", "args": {"name": skill}, "id": uuid.uuid4().hex}
        ],
    )


def parse(content, max_bytes=64_000):
    return parse_skill(content, source="own", max_bytes=max_bytes)


# --- parsing ----------------------------------------------------------------------


def test_parse_valid_skill():
    skill = parse(skill_md(body="1. List PRs.\n2. Group them."))
    assert skill.name == "release-notes"
    assert skill.description == "Write release notes."
    assert skill.body == "1. List PRs.\n2. Group them."
    assert skill.content == skill_md(body="1. List PRs.\n2. Group them.")


@pytest.mark.parametrize(
    ("content", "error"),
    [
        ("no front matter", "front matter"),
        ("---\nname: [unclosed\n---\nbody", "valid YAML"),
        ("---\n- a list\n---\nbody", "mapping"),
        (skill_md(name="Bad_Name"), "lowercase"),
        (skill_md(name="x" * 65), "lowercase"),
        (skill_md(description='""'), "description is required"),
        (skill_md(description="d" * 1025), "longer than"),
        (skill_md(body=""), "no instructions"),
    ],
)
def test_parse_rejects_bad_skills(content, error):
    with pytest.raises(ValueError, match=error):
        parse(content)


def test_parse_enforces_size():
    with pytest.raises(ValueError, match="larger than"):
        parse(skill_md(body="x" * 200), max_bytes=100)


def test_load_shared_skips_bad_and_misplaced_files(tmp_path, caplog):
    (tmp_path / "good").mkdir()
    (tmp_path / "good" / "SKILL.md").write_text(skill_md(name="good"))
    (tmp_path / "wrong-folder").mkdir()
    (tmp_path / "wrong-folder" / "SKILL.md").write_text(skill_md(name="other"))
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "SKILL.md").write_text("no front matter")
    (tmp_path / "notes.md").write_text("not a skill")

    skills = load_shared(tmp_path, max_bytes=64_000)
    assert list(skills) == ["good"]
    assert skills["good"].source == "shared"
    assert "wrong-folder" in caplog.text and "broken" in caplog.text


def test_missing_directory_means_no_shared_skills(tmp_path):
    assert load_shared(tmp_path / "nope", max_bytes=64_000) == {}


# --- in a run ---------------------------------------------------------------------


class StaticTools:
    async def tools_for(self, _user_id, *, own_servers):
        return []


def make_runtime(script, skills_dir, access_control=False):
    cfg = HarnessConfig.model_validate(
        {
            "switches": {"access_control": access_control},
            "models": {"default": "fake/model"},
            "skills": {"dir": str(skills_dir)},
        }
    )
    gate = PolicyGate(cfg, SessionLocal)
    router = ScriptedRouter(script)
    graph = build_graph(
        router=router,
        registry=ToolRegistry(),
        gate=gate,
        sessionmaker=SessionLocal,
        agent_cfg=AgentConfig(system_prompt="Base prompt."),
        checkpointer=InMemorySaver(),
    )
    store = SkillStore(cfg.skills, SessionLocal)
    return AgentRuntime(graph, gate, StaticTools(), max_steps=5, skills=store), router


@pytest.fixture
def skills_dir(tmp_path):
    (tmp_path / "release-notes").mkdir()
    (tmp_path / "release-notes" / "SKILL.md").write_text(
        skill_md(body="Group merged PRs by label.")
    )
    return tmp_path


@pytest.mark.parametrize("access_control", [False, True])
async def test_run_lists_skills_and_loads_one_on_demand(user, skills_dir, access_control):
    who, sid = user  # a non-admin with no grants
    rt, router = make_runtime(
        [load("release-notes"), AIMessage(content="Here they are.")],
        skills_dir,
        access_control=access_control,
    )
    result = await rt.send(who, sid, "write release notes")

    system = router.inputs[0][0]
    assert isinstance(system, SystemMessage)
    assert system.content.startswith("Base prompt.")
    assert "- release-notes: Write release notes." in system.content
    assert "Group merged PRs" not in system.content  # only the listing, not the body
    assert router.seen_tools[0] == ["skills__load_skill"]  # builtin: no grant needed

    assert result.messages[-2].content == "# Skill: release-notes\n\nGroup merged PRs by label."
    assert result.reply == "Here they are."
    async with SessionLocal() as db:
        rows = await db.scalars(select(AuditLog).where(AuditLog.user_id == who.user_id))
        assert [(r.tool, r.decision) for r in rows] == [("skills.load_skill", "allowed")]


async def test_unknown_skill_name_lists_the_available_ones(user, skills_dir):
    who, sid = user
    rt, _ = make_runtime([load("nope"), AIMessage(content="ok")], skills_dir)
    result = await rt.send(who, sid, "hi")
    assert "no skill named 'nope'; available: release-notes" in result.messages[-2].content


async def test_no_skills_means_no_tool_and_no_prompt_section(user, tmp_path):
    who, sid = user
    rt, router = make_runtime([AIMessage(content="hi")], tmp_path)
    await rt.send(who, sid, "hi")
    assert router.seen_tools[0] == []
    assert router.inputs[0][0].content == "Base prompt."


# --- API --------------------------------------------------------------------------


@pytest.fixture
async def api(skills_dir):
    """A client acting as a fresh non-admin user; yields (client, user, store)."""
    async with SessionLocal() as db:
        u = User(username=f"test-{uuid.uuid4().hex[:8]}")
        db.add(u)
        await db.commit()
    store = SkillStore(SkillsConfig(dir=skills_dir, max_per_user=2), SessionLocal)
    app.state.harness = Harness(runtime=None, registry=None, gate=None, mcp=None, skills=store)  # type: ignore[arg-type]
    acting = [u]
    app.dependency_overrides[current_identity] = lambda: Identity(
        user_id=acting[0].id, username=acting[0].username, is_admin=False
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        c.acting = acting  # type: ignore[attr-defined]
        yield c, u, store
    app.dependency_overrides.clear()
    del app.state.harness
    async with SessionLocal() as db:
        await db.execute(delete(User).where(User.id == u.id))  # cascades user_skills
        await db.commit()


async def test_api_add_list_get_replace_disable_delete(api):
    client, user, store = api
    mine = skill_md(name="triage", description="Triage new issues.", body="Label them.")

    r = await client.post("/skills", json={"content": mine})
    assert r.status_code == 201, r.text
    assert r.json() == {
        "name": "triage",
        "description": "Triage new issues.",
        "source": "own",
        "enabled": True,
    }

    listed = (await client.get("/skills")).json()
    assert [(k["name"], k["source"]) for k in listed] == [
        ("release-notes", "shared"),
        ("triage", "own"),
    ]
    assert (await client.get("/skills/triage")).json()["content"] == mine
    assert (await client.get("/skills/release-notes")).json()["source"] == "shared"
    assert set(await store.skills_for(user.id)) == {"release-notes", "triage"}

    changed = skill_md(name="triage", description="Triage issues and PRs.", body="Label all.")
    r = await client.put("/skills/triage", json={"content": changed})
    assert r.json()["description"] == "Triage issues and PRs."
    assert (await store.skills_for(user.id))["triage"].body == "Label all."

    r = await client.put("/skills/triage", json={"content": skill_md(name="renamed")})
    assert r.status_code == 422 and "doesn't match" in r.json()["detail"]

    assert (await client.patch("/skills/triage", json={"enabled": False})).json()[
        "enabled"
    ] is False
    assert set(await store.skills_for(user.id)) == {"release-notes"}

    assert (await client.delete("/skills/triage")).status_code == 204
    assert (await client.get("/skills/triage")).status_code == 404


async def test_api_refuses_bad_duplicate_shared_and_over_limit(api):
    client, _, _ = api
    post = lambda content: client.post("/skills", json={"content": content})  # noqa: E731

    r = await post("no front matter")
    assert r.status_code == 422 and "front matter" in r.json()["detail"]
    assert (await post(skill_md(name="release-notes"))).status_code == 409  # shared name
    assert (await post(skill_md(name="a"))).status_code == 201
    assert (await post(skill_md(name="a"))).status_code == 409
    assert (await post(skill_md(name="b"))).status_code == 201
    assert (await post(skill_md(name="c"))).status_code == 403  # max_per_user=2


async def test_api_skills_are_private(api):
    client, user, _ = api
    await client.post("/skills", json={"content": skill_md(name="secret")})

    async with SessionLocal() as db:
        other = User(username=f"test-{uuid.uuid4().hex[:8]}")
        db.add(other)
        await db.commit()
    try:
        client.acting[0] = other
        assert (await client.get("/skills/secret")).status_code == 404
        assert "secret" not in [k["name"] for k in (await client.get("/skills")).json()]
        assert (await client.delete("/skills/secret")).status_code == 404
    finally:
        client.acting[0] = user
        async with SessionLocal() as db:
            await db.execute(delete(User).where(User.id == other.id))
            await db.commit()


async def test_api_user_skills_switch(api):
    client, _, store = api
    store.cfg.user_skills = False
    r = await client.post("/skills", json={"content": skill_md(name="x")})
    assert r.status_code == 403
    assert [k["name"] for k in (await client.get("/skills")).json()] == ["release-notes"]

from langchain_core.tools import tool

from harness.config import HarnessConfig
from harness.policy import GrantRule, PolicyGate, Verdict
from harness.tools import ToolRegistry


@tool
def create_pr(repo: str, title: str) -> str:
    """Create a pull request."""
    return "ok"


@tool
def merge_pull_request(repo: str, number: int) -> str:
    """Merge a pull request."""
    return "merged"


def make(access_control: bool) -> tuple[PolicyGate, ToolRegistry]:
    cfg = HarnessConfig.model_validate(
        {
            "switches": {"access_control": access_control},
            "models": {"default": "x/y"},
            "approval": {"require_for": ["github.merge_*"]},
        }
    )
    reg = ToolRegistry()
    reg.add("github", create_pr)
    reg.add("github", merge_pull_request)
    return PolicyGate(cfg, sessionmaker=None), reg  # type: ignore[arg-type]


def test_model_facing_names_are_api_safe():
    _, reg = make(False)
    assert [t.tool.name for t in reg.all()] == ["github__create_pr", "github__merge_pull_request"]
    assert [t.id for t in reg.all()] == ["github.create_pr", "github.merge_pull_request"]


def test_switch_off_allows_everything_but_still_asks_approval():
    gate, reg = make(False)
    pr, merge = reg.all()
    assert gate.check(pr, {"repo": "any/thing"}, [], is_admin=False) is Verdict.ALLOW
    assert gate.check(merge, {"repo": "a/b"}, [], is_admin=False) is Verdict.NEEDS_APPROVAL


def test_switch_on_denies_without_grant_and_hides_tool():
    gate, reg = make(True)
    pr, _ = reg.all()
    assert gate.check(pr, {"repo": "a/b"}, [], is_admin=False) is Verdict.DENY
    assert gate.visible(reg.all(), [], is_admin=False) == []


def test_grant_server_tool_and_argument_rules():
    gate, reg = make(True)
    pr, merge = reg.all()
    grants = [GrantRule("github", "create_*", {"repo": ["my-org/*"]})]
    assert gate.visible(reg.all(), grants, is_admin=False) == [pr]
    assert gate.check(pr, {"repo": "my-org/api"}, grants, is_admin=False) is Verdict.ALLOW
    assert gate.check(pr, {"repo": "other/api"}, grants, is_admin=False) is Verdict.DENY
    assert gate.check(merge, {"repo": "my-org/api"}, grants, is_admin=False) is Verdict.DENY


def test_admin_bypasses_grants():
    gate, reg = make(True)
    pr, _ = reg.all()
    assert gate.check(pr, {"repo": "x/y"}, [], is_admin=True) is Verdict.ALLOW

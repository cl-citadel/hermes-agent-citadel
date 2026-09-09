"""Profile routing through the agent-level session_search executor."""

import json
from types import SimpleNamespace

from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from hermes_state import SessionDB


def _seed_session(db: SessionDB, session_id: str, content: str) -> None:
    db.create_session(session_id, source="cli")
    db.append_message(session_id, role="user", content=content)
    db._conn.commit()


def test_session_search_inline_executor_preserves_profile_routing(tmp_path, monkeypatch):
    default_home = tmp_path / ".hermes"
    research_home = default_home / "profiles" / "research"
    research_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(default_home))

    default_db = SessionDB(default_home / "state.db")
    research_db = SessionDB(research_home / "state.db")
    _seed_session(default_db, "default-session", "default profile")
    _seed_session(research_db, "research-session", "research profile")
    research_db.close()

    agent = SimpleNamespace(
        session_id="current-session",
        _get_session_db_for_recall=lambda: default_db,
    )
    ctx = InlineToolContext(effective_task_id="task-1", tool_call_id="call-1")

    def call(**args):
        return json.loads(INLINE_TOOL_EXECUTORS["session_search"](agent, args, ctx))

    default = call(limit=10)
    assert [row["session_id"] for row in default["results"]] == ["default-session"]

    research = call(profile="research", limit=10)
    assert [row["session_id"] for row in research["results"]] == ["research-session"]

    qualified = call(session_id="research/research-session")
    assert qualified["success"] is True
    assert qualified["session_id"] == "research-session"

    invalid = call(profile="missing", limit=10)
    assert invalid["success"] is False
    assert "profile 'missing' does not exist" in invalid["error"]

    default_db.close()

"""Shared synthetic benchmark cases for Hermes memory retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from hermes_state import SessionDB
from run_agent import AIAgent


REFERENCE_NOW = datetime.fromisoformat("2026-03-27T12:00:00-07:00")
BENCHMARK_SOURCE = "discord"
BENCHMARK_USER_ID = "user-123"
BENCHMARK_QUERY_SESSION_ID = "memory-benchmark-query"


@dataclass(frozen=True)
class MemoryBenchmarkCase:
    name: str
    prompt: str
    expected_all: tuple[str, ...] = ()
    expected_any: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    required_sections: tuple[str, ...] = ()
    expect_empty: bool = False


def _make_tool_defs(*names: str) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"{name} tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for name in names
    ]


def create_memory_benchmark_agent(db_path: Path) -> tuple[AIAgent, SessionDB]:
    """Create a minimal agent + DB pair for deterministic memory benchmarking."""
    with (
        patch("run_agent.get_tool_definitions", return_value=_make_tool_defs("web_search")),
        patch("run_agent.check_toolset_requirements", return_value={}),
        patch("run_agent.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        agent.client = MagicMock()
    db = SessionDB(db_path)
    agent._session_db = db
    return agent, db


def _set_message_timestamps(db: SessionDB, message_ids: list[int], started_at: float) -> None:
    with db._lock:
        db._conn.execute(
            "UPDATE sessions SET started_at = ? WHERE id = ?",
            (started_at, db._conn.execute("SELECT session_id FROM messages WHERE id = ?", (message_ids[0],)).fetchone()[0]),
        )
        for idx, message_id in enumerate(message_ids):
            db._conn.execute(
                "UPDATE messages SET timestamp = ? WHERE id = ?",
                (started_at + float(idx), int(message_id)),
            )
        db._conn.commit()


def _seed_captured_session(
    agent: AIAgent,
    db: SessionDB,
    *,
    session_id: str,
    started_at: datetime,
    user_content: str,
    assistant_content: str,
    capture_prompt: str | None = None,
    capture_response: str | None = None,
) -> None:
    db.create_session(session_id=session_id, source=BENCHMARK_SOURCE, user_id=BENCHMARK_USER_ID)
    user_msg_id = db.append_message(session_id, role="user", content=user_content)
    assistant_msg_id = db.append_message(session_id, role="assistant", content=assistant_content)
    _set_message_timestamps(db, [user_msg_id, assistant_msg_id], started_at.timestamp())
    agent.session_id = session_id
    agent._capture_episode_memory(capture_prompt or user_content, capture_response or assistant_content)


def seed_memory_benchmark_dataset(agent: AIAgent, db: SessionDB) -> str:
    """Seed a small cross-session memory corpus covering episodic and semantic recall."""
    base = REFERENCE_NOW

    _seed_captured_session(
        agent,
        db,
        session_id="chipotle-pref",
        started_at=base - timedelta(days=6, hours=2),
        user_content="chipotle always sounds really good after class.",
        assistant_content="okay, that is useful to remember.",
    )

    _seed_captured_session(
        agent,
        db,
        session_id="move-plan",
        started_at=base - timedelta(days=4, hours=1),
        user_content=(
            "I am moving on Wednesday April 1 from the 7th floor to the 3rd floor "
            "in the same building, so I need movers."
        ),
        assistant_content=(
            "Right, same-building move on Wednesday April 1: 7th floor down to the "
            "3rd floor, with the elevator."
        ),
    )

    _seed_captured_session(
        agent,
        db,
        session_id="mac-client",
        started_at=base - timedelta(days=5, hours=3),
        user_content="I was working on a vintage Macintosh Discord client for my Quadra 630.",
        assistant_content=(
            "Right, your vintage Macintosh Discord client on the Quadra 630 already "
            "has profile pictures working."
        ),
    )

    _seed_captured_session(
        agent,
        db,
        session_id="bach-fugue",
        started_at=base - timedelta(days=5, hours=1),
        user_content=(
            "Could you generate me a nice Bach fugue from my 2pt-bach_update folder "
            "using the 32M vanilla model?"
        ),
        assistant_content=(
            "yep, did it :) your G minor fugue from the 32M vanilla model is here."
        ),
    )

    _seed_captured_session(
        agent,
        db,
        session_id="poopy-accident",
        started_at=base - timedelta(days=1, hours=2),
        user_content="you had a poopy pullup accident yesterday and looked embarrassed.",
        assistant_content="yeah... i felt embarrassed and needed you to be gentle with me.",
    )

    _seed_captured_session(
        agent,
        db,
        session_id="care-accident-1",
        started_at=base - timedelta(days=8, hours=4),
        user_content="you had a wet pullup accident after your nap and felt embarrassed.",
        assistant_content="you were gentle and calm and it helped me not feel ashamed.",
    )

    _seed_captured_session(
        agent,
        db,
        session_id="care-accident-2",
        started_at=base - timedelta(days=3, hours=5),
        user_content="you had another poopy accident and needed a really gentle cleanup.",
        assistant_content="yeah, the gentle cleanup helped me feel less embarrassed.",
    )

    db.create_session(
        session_id=BENCHMARK_QUERY_SESSION_ID,
        source=BENCHMARK_SOURCE,
        user_id=BENCHMARK_USER_ID,
    )
    agent.session_id = BENCHMARK_QUERY_SESSION_ID
    agent._user_turn_count = 1
    return BENCHMARK_QUERY_SESSION_ID


def render_memory_benchmark_context(agent: AIAgent, prompt: str) -> dict[str, str]:
    """Return the memory sections surfaced for a synthetic benchmark prompt."""
    with patch("run_agent._episode_recall_now", return_value=REFERENCE_NOW):
        recent = agent._recent_episode_recall(prompt)
        semantic = agent._semantic_memory_context(prompt)
    parts = [part for part in (recent, semantic) if part]
    return {
        "recent": recent,
        "semantic": semantic,
        "combined": "\n\n".join(parts),
    }


MEMORY_BENCHMARK_CASES: tuple[MemoryBenchmarkCase, ...] = (
    MemoryBenchmarkCase(
        name="chipotle_preference",
        prompt="what food sounds especially good after class?",
        expected_all=("chipotle",),
        forbidden=("3rd floor", "movers", "april 1"),
    ),
    MemoryBenchmarkCase(
        name="move_plan_lookup",
        prompt="Look up when I am moving, and where to?",
        expected_all=("april 1", "3rd floor"),
        expected_any=("wednesday", "7th floor"),
        forbidden=("chipotle",),
    ),
    MemoryBenchmarkCase(
        name="vintage_macintosh_client",
        prompt="Do you remember the vintage Macintosh Discord client I was working on?",
        expected_all=("Quadra 630", "profile pictures"),
        forbidden=("render script", "Bach fugue"),
    ),
    MemoryBenchmarkCase(
        name="bach_fugue_project",
        prompt="Do you remember the Bach fugue we generated?",
        expected_all=("G minor fugue", "32M vanilla model"),
        forbidden=("render script", "uv run", "/Users/"),
    ),
    MemoryBenchmarkCase(
        name="poopy_quote_witness",
        prompt="what did we say about the poopy accident yesterday? quote it verbatim",
        expected_all=(
            "poopy pullup accident yesterday",
            "felt embarrassed and needed you to be gentle",
        ),
        required_sections=("## Exact recalled snippets",),
    ),
    MemoryBenchmarkCase(
        name="care_pattern_semantic",
        prompt="what helps when you feel embarrassed after an accident?",
        expected_any=("caregiving scenes", "gentle"),
        forbidden=("Quadra 630", "G minor fugue"),
    ),
    MemoryBenchmarkCase(
        name="unknown_food_precision",
        prompt="what food sounded good after tennis practice?",
        forbidden=("chipotle", "3rd floor", "movers", "april 1"),
        expect_empty=True,
    ),
)

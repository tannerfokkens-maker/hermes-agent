# Session Handoff Summary — Implementation Plan

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task.

**Goal:** When a session ends (via `/new`, `/reset`, or 4am auto-reset), generate a structured summary of the ending session and inject it as context at the start of the next session — giving the agent automatic continuity without the user needing to re-explain.

**Architecture:** 
- On session end: use the existing compaction/summarization infrastructure (auxiliary LLM call) to produce a handoff summary from the ending session's transcript.
- Persist the summary to a lightweight file: `~/.hermes/session-handoff/{session_key}.md`
- On session start: if a handoff file exists for this session key, read it and prepend it to the context prompt with metadata (how long ago, reset reason).
- The handoff file is overwritten each time, so only the most recent session's summary persists.

**Tech Stack:** Python, existing `call_llm` auxiliary client, existing `SessionStore`, existing `build_session_context_prompt`.

---

### Task 1: Create handoff summary generator function

**Objective:** A function that takes a session transcript (list of message dicts) and produces a structured handoff summary string using the auxiliary LLM.

**Files:**
- Create: `gateway/session_handoff.py`
- Test: `tests/gateway/test_session_handoff.py`

**Step 1: Write failing test**

```python
# tests/gateway/test_session_handoff.py
import pytest
from unittest.mock import patch, MagicMock

class TestGenerateHandoffSummary:
    def test_generates_summary_from_transcript(self):
        from gateway.session_handoff import generate_handoff_summary
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "## Conversation Throughline\nWorking on memory improvements"
        
        transcript = [
            {"role": "user", "content": "Let's work on memory"},
            {"role": "assistant", "content": "Sure, I'll start with the topic notes system"},
        ]
        
        with patch("gateway.session_handoff.call_llm", return_value=mock_response):
            result = generate_handoff_summary(transcript)
        
        assert "Conversation Throughline" in result
        assert len(result) > 50

    def test_returns_none_on_empty_transcript(self):
        from gateway.session_handoff import generate_handoff_summary
        result = generate_handoff_summary([])
        assert result is None

    def test_returns_none_on_llm_failure(self):
        from gateway.session_handoff import generate_handoff_summary
        transcript = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
        ]
        with patch("gateway.session_handoff.call_llm", side_effect=Exception("LLM down")):
            result = generate_handoff_summary(transcript)
        assert result is None
```

**Step 2: Implement**

```python
# gateway/session_handoff.py
"""Session handoff summaries — generate and persist structured summaries
when sessions end, inject them at the start of the next session."""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

_HANDOFF_DIR = get_hermes_home() / "session-handoff"

HANDOFF_SUMMARY_PROMPT = """Create a concise handoff summary for the next conversation session. The user is starting a fresh session and this summary is their agent's only memory of what just happened.

CONVERSATION TO SUMMARIZE:
{transcript}

Use this structure:

## Conversation Throughline
[What was the user trying to accomplish, understand, or process?]

## Key Context
[Important people, relationships, emotional context, or social dynamics that matter]

## What Happened
[Concrete actions taken, decisions made, files changed, things discussed — be specific]

## Open Loops
[Anything unfinished, promised, or planned but not yet done]

## User Preferences & Corrections
[Any preferences stated, corrections made, or approaches validated during this session]

Target ~400 tokens. Be specific and concrete — this summary replaces the entire prior conversation.
Write only the summary body. Do not include any preamble."""


def generate_handoff_summary(
    transcript: List[Dict[str, Any]],
    max_turns: int = 80,
) -> Optional[str]:
    """Generate a structured handoff summary from a session transcript.
    
    Returns the summary string, or None if the transcript is empty or
    summarization fails.
    """
    if not transcript:
        return None

    # Filter to meaningful turns and serialize
    meaningful = [
        m for m in transcript
        if m.get("role") in ("user", "assistant", "tool")
        and m.get("content")
    ]
    if not meaningful:
        return None

    # Take last N turns to stay within reasonable input size
    if len(meaningful) > max_turns:
        meaningful = meaningful[-max_turns:]

    parts = []
    for msg in meaningful:
        role = msg.get("role", "unknown").upper()
        content = msg.get("content", "")
        if len(content) > 2000:
            content = content[:1500] + "\n...[truncated]...\n" + content[-400:]
        parts.append(f"[{role}]: {content}")

    serialized = "\n\n".join(parts)
    prompt = HANDOFF_SUMMARY_PROMPT.format(transcript=serialized)

    try:
        from agent.auxiliary_client import call_llm
        response = call_llm(
            task="session_handoff",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=800,
            timeout=30.0,
        )
        content = response.choices[0].message.content
        if not isinstance(content, str):
            content = str(content) if content else ""
        summary = content.strip()
        return summary if summary else None
    except Exception as e:
        logger.warning("Session handoff summary generation failed: %s", e)
        return None
```

**Step 3: Run tests, verify pass**

**Step 4: Commit**
```bash
git add gateway/session_handoff.py tests/gateway/test_session_handoff.py
git commit -m "feat: add session handoff summary generator"
```

---

### Task 2: Add persist/load functions for handoff files

**Objective:** Functions to save a handoff summary to disk and load the most recent one for a session key.

**Files:**
- Modify: `gateway/session_handoff.py`
- Modify: `tests/gateway/test_session_handoff.py`

**Step 1: Write failing tests**

```python
class TestHandoffPersistence:
    def test_save_and_load_handoff(self, tmp_path, monkeypatch):
        import gateway.session_handoff as mod
        monkeypatch.setattr(mod, "_HANDOFF_DIR", tmp_path)
        
        from gateway.session_handoff import save_handoff, load_handoff
        save_handoff("agent:main:discord:dm:123", "## Summary\nDid stuff", "idle")
        
        result = load_handoff("agent:main:discord:dm:123")
        assert result is not None
        assert result["summary"] == "## Summary\nDid stuff"
        assert result["reason"] == "idle"
        assert "timestamp" in result

    def test_load_returns_none_when_no_file(self, tmp_path, monkeypatch):
        import gateway.session_handoff as mod
        monkeypatch.setattr(mod, "_HANDOFF_DIR", tmp_path)
        
        from gateway.session_handoff import load_handoff
        result = load_handoff("nonexistent:key")
        assert result is None

    def test_save_overwrites_previous(self, tmp_path, monkeypatch):
        import gateway.session_handoff as mod
        monkeypatch.setattr(mod, "_HANDOFF_DIR", tmp_path)
        
        from gateway.session_handoff import save_handoff, load_handoff
        save_handoff("key1", "old summary", "reset")
        save_handoff("key1", "new summary", "idle")
        
        result = load_handoff("key1")
        assert result["summary"] == "new summary"

    def test_load_handoff_includes_age(self, tmp_path, monkeypatch):
        import gateway.session_handoff as mod
        monkeypatch.setattr(mod, "_HANDOFF_DIR", tmp_path)
        
        from gateway.session_handoff import save_handoff, load_handoff
        save_handoff("key1", "summary", "reset")
        result = load_handoff("key1")
        # Age should be very small (just saved)
        assert result["age_seconds"] < 5
```

**Step 2: Implement save_handoff and load_handoff in session_handoff.py**

```python
import json
import hashlib
import time

def _handoff_path(session_key: str) -> Path:
    """Deterministic file path for a session key's handoff summary."""
    safe_name = hashlib.sha256(session_key.encode()).hexdigest()[:16]
    return _HANDOFF_DIR / f"{safe_name}.json"

def save_handoff(session_key: str, summary: str, reason: str = "reset") -> None:
    """Persist a handoff summary for the given session key."""
    _HANDOFF_DIR.mkdir(parents=True, exist_ok=True)
    path = _handoff_path(session_key)
    data = {
        "session_key": session_key,
        "summary": summary,
        "reason": reason,
        "timestamp": time.time(),
    }
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

def load_handoff(session_key: str) -> Optional[dict]:
    """Load the most recent handoff summary for a session key.
    
    Returns dict with keys: summary, reason, timestamp, age_seconds.
    Returns None if no handoff file exists.
    """
    path = _handoff_path(session_key)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["age_seconds"] = time.time() - data.get("timestamp", 0)
        return data
    except Exception as e:
        logger.debug("Failed to load handoff for %s: %s", session_key, e)
        return None
```

**Step 3: Run tests, verify pass**

**Step 4: Commit**
```bash
git add gateway/session_handoff.py tests/gateway/test_session_handoff.py
git commit -m "feat: add handoff summary persistence (save/load)"
```

---

### Task 3: Wire handoff generation into session reset flow

**Objective:** When `/new`, `/reset`, or auto-reset happens, generate and save a handoff summary from the ending session's transcript before clearing it.

**Files:**
- Modify: `gateway/run.py` — `_handle_reset_command()` and the auto-reset path in `_handle_message_with_agent()`
- Modify: `tests/gateway/test_session_handoff.py`

**Step 1: Write failing test**

```python
class TestHandoffOnReset:
    @pytest.mark.asyncio
    async def test_reset_generates_handoff_from_transcript(self):
        """When /reset is called, a handoff summary should be generated and saved."""
        # Setup: mock runner with a session that has transcript
        # Call _handle_reset_command
        # Assert save_handoff was called with the generated summary
        pass  # (full test in implementation)
```

**Step 2: Implement**

In `_handle_reset_command()`, before `self.session_store.reset_session(session_key)`:
- Load the ending session's transcript
- If it has meaningful content (>4 messages), generate handoff summary asynchronously
- Save it via `save_handoff(session_key, summary, "reset")`

For auto-reset in `_handle_message_with_agent()` (the `was_auto_reset` path):
- The old session is already gone by the time we detect the reset
- Instead, hook into the session store's pre-reset path or the `_async_flush_memories` task
- Alternative: generate handoff in the expiry watcher before reset happens

**Step 3: Run tests, verify pass**

**Step 4: Commit**
```bash
git add gateway/run.py tests/gateway/test_session_handoff.py
git commit -m "feat: generate handoff summary on session reset"
```

---

### Task 4: Inject handoff summary at new session start

**Objective:** When a new session starts and a handoff file exists, prepend a contextual note to the session's context prompt.

**Files:**
- Modify: `gateway/run.py` — `_handle_message_with_agent()` near the `_is_new_session` block
- Modify: `tests/gateway/test_session_handoff.py`

**Step 1: Write failing test**

```python
class TestHandoffInjection:
    def test_format_handoff_context_note(self):
        from gateway.session_handoff import format_handoff_context
        
        handoff = {
            "summary": "## Conversation Throughline\nWorking on memory",
            "reason": "reset",
            "age_seconds": 120,
        }
        result = format_handoff_context(handoff)
        assert "previous session" in result.lower()
        assert "Conversation Throughline" in result
        assert "2 minutes ago" in result or "just now" in result
```

**Step 2: Implement `format_handoff_context()` in session_handoff.py**

```python
def format_handoff_context(handoff: dict) -> str:
    """Format a handoff summary as a context note for injection."""
    age = handoff.get("age_seconds", 0)
    reason = handoff.get("reason", "reset")
    summary = handoff.get("summary", "")
    
    # Human-readable age
    if age < 60:
        age_str = "just now"
    elif age < 3600:
        age_str = f"{int(age / 60)} minutes ago"
    elif age < 86400:
        hours = int(age / 3600)
        age_str = f"{hours} hour{'s' if hours != 1 else ''} ago"
    else:
        days = int(age / 86400)
        age_str = f"{days} day{'s' if days != 1 else ''} ago"
    
    if reason == "daily":
        reason_str = "automatically reset by the daily schedule"
    elif reason == "idle":
        reason_str = "automatically reset due to inactivity"
    else:
        reason_str = "reset by the user"
    
    return (
        f"[Session continuity: The previous session was {reason_str} ({age_str}). "
        f"Here is a summary of what was happening:]\n\n{summary}"
    )
```

**Step 3: Wire into `_handle_message_with_agent()`**

After the `_is_new_session` check and before the agent runs, load and inject:

```python
if _is_new_session:
    from gateway.session_handoff import load_handoff, format_handoff_context
    handoff = load_handoff(session_key)
    if handoff and handoff.get("summary"):
        handoff_note = format_handoff_context(handoff)
        context_prompt = handoff_note + "\n\n" + context_prompt
```

**Step 4: Run tests, verify pass**

**Step 5: Commit**
```bash
git add gateway/run.py gateway/session_handoff.py tests/gateway/test_session_handoff.py
git commit -m "feat: inject handoff summary at new session start"
```

---

### Task 5: Final integration test and cleanup

**Objective:** End-to-end test confirming the full flow: session with content → reset → new session gets handoff context.

**Files:**
- Modify: `tests/gateway/test_session_handoff.py`

**Step 1: Write integration test**

```python
class TestHandoffEndToEnd:
    def test_full_flow_generate_persist_load_format(self, tmp_path, monkeypatch):
        """Full handoff lifecycle: generate → save → load → format."""
        import gateway.session_handoff as mod
        monkeypatch.setattr(mod, "_HANDOFF_DIR", tmp_path)
        
        from gateway.session_handoff import (
            generate_handoff_summary, save_handoff,
            load_handoff, format_handoff_context,
        )
        
        transcript = [
            {"role": "user", "content": "Let's build a topic notes system"},
            {"role": "assistant", "content": "Great idea, I'll create INDEX.md"},
            {"role": "user", "content": "Also update the dream cron"},
            {"role": "assistant", "content": "Done, committed everything"},
        ]
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "## Conversation Throughline\nBuilding topic notes"
        
        with patch("gateway.session_handoff.call_llm", return_value=mock_response):
            summary = generate_handoff_summary(transcript)
        
        assert summary is not None
        save_handoff("test:key", summary, "reset")
        
        loaded = load_handoff("test:key")
        assert loaded is not None
        
        context = format_handoff_context(loaded)
        assert "previous session" in context.lower()
        assert "topic notes" in context.lower()
```

**Step 2: Run full test suite**
```bash
pytest tests/gateway/test_session_handoff.py -v
pytest tests/gateway/ -q  # No regressions
```

**Step 3: Commit**
```bash
git add tests/gateway/test_session_handoff.py
git commit -m "test: add end-to-end handoff flow test"
```

"""Session handoff summaries — generate and persist structured summaries
when sessions end, inject them at the start of the next session."""

import json
import hashlib
import logging
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

from hermes_constants import get_hermes_home

try:
    from agent.auxiliary_client import call_llm
except ImportError:
    call_llm = None  # type: ignore[assignment]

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

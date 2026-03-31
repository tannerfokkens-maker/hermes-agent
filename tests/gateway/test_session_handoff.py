"""Tests for session handoff summary generation, persistence, and wiring."""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock
import asyncio


# ─── Task 1 & 2 stubs (basic module-level tests) ───────────────────────────


class TestGenerateHandoffSummary:
    def test_generates_summary_from_transcript(self):
        from gateway.session_handoff import generate_handoff_summary

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = (
            "## Conversation Throughline\nWorking on memory improvements"
        )

        transcript = [
            {"role": "user", "content": "Let's work on memory"},
            {"role": "assistant", "content": "Sure, I'll start with the topic notes system"},
        ]

        import gateway.session_handoff as _mod
        with patch.object(_mod, "call_llm", return_value=mock_response):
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
        import gateway.session_handoff as _mod
        with patch.object(
            _mod, "call_llm", side_effect=Exception("LLM down")
        ):
            result = generate_handoff_summary(transcript)
        assert result is None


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
        assert result["age_seconds"] < 5


# ─── Task 3: Handoff generation on reset ───────────────────────────────────


class TestHandoffOnReset:
    """Test that _handle_reset_command generates and saves a handoff summary."""

    @pytest.mark.asyncio
    async def test_reset_generates_handoff_from_transcript(self):
        """When /reset is called with a session that has transcript, handoff is generated and saved."""
        from gateway.session_handoff import save_handoff

        # Create a mock runner with just enough structure
        runner = MagicMock()
        runner._background_tasks = set()
        runner.hooks = AsyncMock()

        # Mock session store
        old_entry = MagicMock()
        old_entry.session_id = "old-session-123"
        runner.session_store = MagicMock()
        runner.session_store._entries = {"test:key": old_entry}
        runner.session_store.reset_session.return_value = MagicMock()

        # Mock transcript
        transcript = [
            {"role": "user", "content": "Let's work on memory"},
            {"role": "assistant", "content": "Sure thing"},
            {"role": "user", "content": "How's it going?"},
            {"role": "assistant", "content": "Great progress"},
            {"role": "user", "content": "What about tests?"},
            {"role": "assistant", "content": "Writing them now"},
        ]
        runner.session_store.load_transcript.return_value = transcript

        # Mock event
        event = MagicMock()
        event.source = MagicMock()
        event.source.platform = MagicMock()
        event.source.platform.value = "discord"
        event.source.user_id = "user123"

        runner._session_key_for_source.return_value = "test:key"
        runner._shutdown_gateway_honcho = MagicMock()
        runner._evict_cached_agent = MagicMock()
        runner._async_flush_memories = AsyncMock()

        # Patch the handoff functions at the source module
        with patch(
            "gateway.session_handoff.generate_handoff_summary"
        ) as mock_gen, patch("gateway.session_handoff.save_handoff") as mock_save:
            mock_gen.return_value = "## Summary\nDid memory work"

            from gateway.run import GatewayRunner

            result = await GatewayRunner._handle_reset_command(runner, event)

        assert "Session reset" in result or "session" in result.lower()
        # The handoff generation should have been attempted
        mock_gen.assert_called_once()
        # Transcript should have been loaded using the OLD session id
        runner.session_store.load_transcript.assert_called_with("old-session-123")
        # Save should have been called with the session key and summary
        mock_save.assert_called_once_with("test:key", "## Summary\nDid memory work", "reset")

    @pytest.mark.asyncio
    async def test_reset_skips_handoff_on_short_transcript(self):
        """Handoff should be skipped if transcript has <= 4 messages."""
        runner = MagicMock()
        runner._background_tasks = set()
        runner.hooks = AsyncMock()

        old_entry = MagicMock()
        old_entry.session_id = "old-session-short"
        runner.session_store = MagicMock()
        runner.session_store._entries = {"test:key": old_entry}
        runner.session_store.reset_session.return_value = MagicMock()
        runner.session_store.load_transcript.return_value = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]

        event = MagicMock()
        event.source = MagicMock()
        event.source.platform = MagicMock()
        event.source.platform.value = "discord"
        event.source.user_id = "user123"

        runner._session_key_for_source.return_value = "test:key"
        runner._shutdown_gateway_honcho = MagicMock()
        runner._evict_cached_agent = MagicMock()
        runner._async_flush_memories = AsyncMock()

        with patch(
            "gateway.session_handoff.generate_handoff_summary"
        ) as mock_gen, patch("gateway.session_handoff.save_handoff") as mock_save:
            from gateway.run import GatewayRunner

            result = await GatewayRunner._handle_reset_command(runner, event)

        # Should NOT have tried to generate a handoff for short transcripts
        mock_gen.assert_not_called()
        mock_save.assert_not_called()

    @pytest.mark.asyncio
    async def test_reset_continues_on_handoff_failure(self):
        """If handoff generation fails, reset should still succeed."""
        runner = MagicMock()
        runner._background_tasks = set()
        runner.hooks = AsyncMock()

        old_entry = MagicMock()
        old_entry.session_id = "old-session-fail"
        runner.session_store = MagicMock()
        runner.session_store._entries = {"test:key": old_entry}
        runner.session_store.reset_session.return_value = MagicMock()
        runner.session_store.load_transcript.return_value = [
            {"role": "user", "content": "msg1"},
            {"role": "assistant", "content": "msg2"},
            {"role": "user", "content": "msg3"},
            {"role": "assistant", "content": "msg4"},
            {"role": "user", "content": "msg5"},
            {"role": "assistant", "content": "msg6"},
        ]

        event = MagicMock()
        event.source = MagicMock()
        event.source.platform = MagicMock()
        event.source.platform.value = "discord"
        event.source.user_id = "user123"

        runner._session_key_for_source.return_value = "test:key"
        runner._shutdown_gateway_honcho = MagicMock()
        runner._evict_cached_agent = MagicMock()
        runner._async_flush_memories = AsyncMock()

        with patch(
            "gateway.session_handoff.generate_handoff_summary",
            side_effect=Exception("LLM exploded"),
        ) as mock_gen, patch("gateway.session_handoff.save_handoff") as mock_save:
            from gateway.run import GatewayRunner

            result = await GatewayRunner._handle_reset_command(runner, event)

        # Reset should still have succeeded
        assert "Session reset" in result or "session" in result.lower()
        runner.session_store.reset_session.assert_called_once()
        mock_save.assert_not_called()


# ─── Task 4: Handoff injection at new session start ────────────────────────


class TestHandoffInjection:
    def test_format_handoff_context_reset(self):
        from gateway.session_handoff import format_handoff_context

        handoff = {
            "summary": "## Conversation Throughline\nWorking on memory",
            "reason": "reset",
            "age_seconds": 120,
        }
        result = format_handoff_context(handoff)
        assert "previous session" in result.lower()
        assert "Conversation Throughline" in result
        assert "2 minutes ago" in result

    def test_format_handoff_context_idle(self):
        from gateway.session_handoff import format_handoff_context

        handoff = {
            "summary": "## Summary\nStuff happened",
            "reason": "idle",
            "age_seconds": 7200,
        }
        result = format_handoff_context(handoff)
        assert "inactivity" in result.lower()
        assert "2 hours ago" in result

    def test_format_handoff_context_daily(self):
        from gateway.session_handoff import format_handoff_context

        handoff = {
            "summary": "## Summary\nDaily reset",
            "reason": "daily",
            "age_seconds": 30,
        }
        result = format_handoff_context(handoff)
        assert "daily schedule" in result.lower()
        assert "just now" in result

    def test_format_handoff_context_just_now(self):
        from gateway.session_handoff import format_handoff_context

        handoff = {
            "summary": "## Summary\nQuick",
            "reason": "reset",
            "age_seconds": 5,
        }
        result = format_handoff_context(handoff)
        assert "just now" in result


class TestHandoffEndToEnd:
    def test_full_flow_generate_persist_load_format(self, tmp_path, monkeypatch):
        """Full handoff lifecycle: generate → save → load → format."""
        import gateway.session_handoff as mod

        monkeypatch.setattr(mod, "_HANDOFF_DIR", tmp_path)

        from gateway.session_handoff import (
            generate_handoff_summary,
            save_handoff,
            load_handoff,
            format_handoff_context,
        )

        transcript = [
            {"role": "user", "content": "Let's build a topic notes system"},
            {"role": "assistant", "content": "Great idea, I'll create INDEX.md"},
            {"role": "user", "content": "Also update the dream cron"},
            {"role": "assistant", "content": "Done, committed everything"},
        ]

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = (
            "## Conversation Throughline\nBuilding topic notes"
        )

        import gateway.session_handoff as _mod
        with patch.object(_mod, "call_llm", return_value=mock_response):
            summary = generate_handoff_summary(transcript)

        assert summary is not None
        save_handoff("test:key", summary, "reset")

        loaded = load_handoff("test:key")
        assert loaded is not None

        context = format_handoff_context(loaded)
        assert "previous session" in context.lower()
        assert "topic notes" in context.lower()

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

        with patch("agent.auxiliary_client.call_llm", return_value=mock_response):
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
        with patch("agent.auxiliary_client.call_llm", side_effect=Exception("LLM down")):
            result = generate_handoff_summary(transcript)
        assert result is None

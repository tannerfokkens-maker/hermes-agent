"""Data-driven benchmark tests for Hermes memory capture and retrieval."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.fakes.memory_benchmark_cases import (
    MEMORY_BENCHMARK_CASES,
    create_memory_benchmark_agent,
    render_memory_benchmark_context,
    seed_memory_benchmark_dataset,
)


@pytest.fixture()
def memory_benchmark_state(tmp_path):
    db_path = tmp_path / "memory_benchmark.db"
    agent, db = create_memory_benchmark_agent(Path(db_path))
    try:
        seed_memory_benchmark_dataset(agent, db)
        yield agent, db
    finally:
        db.close()


@pytest.mark.parametrize("case", MEMORY_BENCHMARK_CASES, ids=lambda case: case.name)
def test_memory_benchmark_cases(memory_benchmark_state, case):
    agent, _db = memory_benchmark_state
    result = render_memory_benchmark_context(agent, case.prompt)
    combined = result["combined"]
    lowered = combined.lower()

    if case.expect_empty:
        assert not combined.strip()

    for required in case.required_sections:
        assert required in combined

    for expected in case.expected_all:
        assert expected.lower() in lowered

    if case.expected_any:
        assert any(option.lower() in lowered for option in case.expected_any)

    for forbidden in case.forbidden:
        assert forbidden.lower() not in lowered

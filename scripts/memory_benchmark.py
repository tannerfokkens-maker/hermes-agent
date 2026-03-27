#!/usr/bin/env python3
"""Run the synthetic Hermes memory benchmark and print a compact report."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.fakes.memory_benchmark_cases import (  # noqa: E402
    MEMORY_BENCHMARK_CASES,
    create_memory_benchmark_agent,
    render_memory_benchmark_context,
    seed_memory_benchmark_dataset,
)


def _evaluate_case(case, combined: str) -> list[str]:
    lowered = combined.lower()
    problems: list[str] = []
    if case.expect_empty and combined.strip():
        problems.append("expected empty context")
    for section in case.required_sections:
        if section not in combined:
            problems.append(f"missing section: {section}")
    for expected in case.expected_all:
        if expected.lower() not in lowered:
            problems.append(f"missing: {expected}")
    if case.expected_any and not any(option.lower() in lowered for option in case.expected_any):
        problems.append("missing any-of: " + ", ".join(case.expected_any))
    for forbidden in case.forbidden:
        if forbidden.lower() in lowered:
            problems.append(f"unexpected: {forbidden}")
    return problems


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="hermes-memory-benchmark-") as tmp_dir:
        agent, db = create_memory_benchmark_agent(Path(tmp_dir) / "memory_benchmark.db")
        try:
            seed_memory_benchmark_dataset(agent, db)
            passed = 0
            total = len(MEMORY_BENCHMARK_CASES)
            for case in MEMORY_BENCHMARK_CASES:
                result = render_memory_benchmark_context(agent, case.prompt)
                combined = result["combined"]
                problems = _evaluate_case(case, combined)
                status = "PASS" if not problems else "FAIL"
                if not problems:
                    passed += 1
                print(f"{status}  {case.name}")
                print(f"  prompt: {case.prompt}")
                if problems:
                    for problem in problems:
                        print(f"  - {problem}")
                context = combined.strip() or "(empty)"
                preview = context.replace("\n", " | ")
                if len(preview) > 240:
                    preview = preview[:237] + "..."
                print(f"  context: {preview}")
                print()
            print(f"Summary: {passed}/{total} passed")
            return 0 if passed == total else 1
        finally:
            db.close()


if __name__ == "__main__":
    raise SystemExit(main())

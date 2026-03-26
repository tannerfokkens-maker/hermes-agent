#!/usr/bin/env python3
"""Live Leander smoke harness for LM Studio stateful Responses testing.

This script exercises the real Hermes prompt stack for Leander while keeping
the run isolated from durable state:
- uses SOUL.md and a Discord-like session context
- uses the configured local fallback model route
- disables local memory, Honcho sync, session DB writes, and session logs
- stubs tool execution so no files or memories can be modified

It prints both model replies and the key request-shape details that matter for
stateful local Responses reuse on the second turn.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import types
import uuid
from pathlib import Path
from typing import Any

import yaml


sys.modules.setdefault("fire", types.SimpleNamespace(Fire=lambda *a, **k: None))
sys.modules.setdefault("firecrawl", types.SimpleNamespace(Firecrawl=object))
sys.modules.setdefault("fal_client", types.SimpleNamespace())

import run_agent
from gateway.config import Platform
from gateway.session import SessionContext, SessionSource, build_session_context_prompt


HERMES_HOME = Path.home() / ".hermes"
CONFIG_PATH = HERMES_HOME / "config.yaml"


def _load_route(route_name: str) -> dict[str, Any]:
    with open(CONFIG_PATH, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}

    if route_name == "fallback":
        route = copy.deepcopy(cfg.get("fallback_model") or {})
    elif route_name == "cron-default":
        route = copy.deepcopy((cfg.get("cron") or {}).get("default_route") or {})
    else:
        raise ValueError(f"Unsupported route_name: {route_name}")

    required = ("model", "provider", "base_url", "api_mode", "api_key")
    missing = [key for key in required if not str(route.get(key) or "").strip()]
    if missing:
        raise ValueError(
            f"Configured route '{route_name}' is missing required keys: {', '.join(missing)}"
        )
    return route


def _build_gateway_like_context(user_name: str) -> str:
    session_id = f"smoke_{uuid.uuid4().hex[:8]}"
    source = SessionSource(
        platform=Platform.DISCORD,
        chat_id="discord:leander-smoke",
        chat_name="Leander Smoke DM",
        chat_type="dm",
        user_id="user_leander_smoke",
        user_name=user_name,
    )
    context = SessionContext(
        source=source,
        connected_platforms=[Platform.LOCAL, Platform.DISCORD],
        home_channels={},
        session_key="discord:leander-smoke",
        session_id=session_id,
    )
    return build_session_context_prompt(context, redact_pii=False)


def _extract_output_text(response: Any) -> str:
    parts: list[str] = []
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", None) != "message":
            continue
        for content_item in getattr(item, "content", []) or []:
            if getattr(content_item, "type", None) == "output_text":
                text = getattr(content_item, "text", None)
                if isinstance(text, str):
                    parts.append(text)
    return "".join(parts).strip()


def _format_request_summary(request: dict[str, Any]) -> dict[str, Any]:
    input_items = request.get("input") or []
    preview = []
    for item in input_items[:3]:
        if not isinstance(item, dict):
            preview.append(str(item))
            continue
        preview_item = {}
        for key in ("role", "type", "call_id", "name", "content", "output"):
            if key not in item:
                continue
            value = item[key]
            if isinstance(value, str) and len(value) > 180:
                value = value[:180] + "..."
            preview_item[key] = value
        preview.append(preview_item)
    return {
        "model": request.get("model"),
        "store": request.get("store"),
        "previous_response_id": request.get("previous_response_id"),
        "tool_choice": request.get("tool_choice"),
        "input_items": len(input_items),
        "preview": preview,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an isolated live Leander smoke conversation.")
    parser.add_argument(
        "--route",
        choices=("fallback", "cron-default"),
        default="fallback",
        help="Which configured local route to use.",
    )
    parser.add_argument(
        "--user-name",
        default="Tanner",
        help="User display name for the Discord-like session context.",
    )
    parser.add_argument(
        "--message-1",
        default="hey leander, i'm testing something with hermes rn. can you just answer normally for a sec?",
        help="First user message.",
    )
    parser.add_argument(
        "--message-2",
        default="cool, now in one sentence tell me what snack sounds best rn",
        help="Second user message.",
    )
    args = parser.parse_args()

    route = _load_route(args.route)
    context_prompt = _build_gateway_like_context(args.user_name)
    session_id = f"leander_smoke_{uuid.uuid4().hex[:10]}"

    agent = run_agent.AIAgent(
        model=route["model"],
        provider=route["provider"],
        base_url=route["base_url"],
        api_mode=route["api_mode"],
        api_key=route["api_key"],
        quiet_mode=True,
        verbose_logging=False,
        max_iterations=4,
        session_id=session_id,
        platform="discord",
        skip_memory=True,
        skip_context_files=False,
        ephemeral_system_prompt=context_prompt,
    )

    # Isolate this run from durable state.
    agent._persist_session = lambda messages, history=None: None
    agent._save_session_log = lambda messages: None
    agent._save_trajectory = lambda messages, user_message, completed: None
    agent._cleanup_task_resources = lambda task_id: None

    # Keep the normal tool/schema prompt surface, but disable execution so the
    # smoke run cannot write files or touch memory if the model reaches for tools.
    def _disabled_execute_tool_calls(assistant_message, messages, effective_task_id, api_call_count=0):
        for call in getattr(assistant_message, "tool_calls", []) or []:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": getattr(call, "id", "smoke_disabled"),
                    "content": json.dumps(
                        {
                            "ok": False,
                            "smoke_test": True,
                            "message": "Tool execution disabled for isolated Leander smoke run.",
                        }
                    ),
                }
            )

    agent._execute_tool_calls = _disabled_execute_tool_calls

    recorded_requests: list[dict[str, Any]] = []
    original_api_call = agent._interruptible_api_call

    def _recording_api_call(api_kwargs):
        recorded_requests.append(copy.deepcopy(api_kwargs))
        return original_api_call(api_kwargs)

    agent._interruptible_api_call = _recording_api_call

    print("Isolation:")
    print("  skip_memory=True")
    print("  sync_honcho=False")
    print("  session_db=None")
    print("  _persist_session/_save_session_log/_save_trajectory disabled")
    print("  tool execution disabled")
    print("")
    print("Route:")
    print(json.dumps({k: route[k] for k in ("model", "provider", "base_url", "api_mode")}, indent=2))
    print("")

    first = agent.run_conversation(args.message_1, sync_honcho=False)
    second = agent.run_conversation(
        args.message_2,
        conversation_history=first["messages"],
        sync_honcho=False,
    )

    print("Replies:")
    print(f"  1. {first.get('final_response')!r}")
    print(f"  2. {second.get('final_response')!r}")
    print("")

    print("Prompt Summary:")
    print(
        json.dumps(
            {
                "system_prompt_chars": len(agent._cached_system_prompt or ""),
                "tool_count": len(agent.tools or []),
                "stateful_local_responses": agent._uses_stateful_local_responses(),
            },
            indent=2,
        )
    )
    print("")

    print("Request Summaries:")
    for idx, request in enumerate(recorded_requests, start=1):
        print(f"  Request {idx}:")
        print(json.dumps(_format_request_summary(request), indent=2))
    print("")

    if len(recorded_requests) >= 2:
        second_request = recorded_requests[1]
        second_input = second_request.get("input") or []
        print("Second Turn Verdict:")
        print(
            json.dumps(
                {
                    "has_previous_response_id": bool(second_request.get("previous_response_id")),
                    "second_turn_input_items": len(second_input),
                    "second_turn_only_user_delta": (
                        len(second_input) == 1
                        and isinstance(second_input[0], dict)
                        and second_input[0].get("role") == "user"
                    ),
                },
                indent=2,
            )
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

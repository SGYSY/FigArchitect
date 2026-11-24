"""Opt-in GPT-6 Responses transport; the existing Sol controller is unchanged.

The figure state machine still owns tools and budgets. This module only adapts
the provider envelope, not the prompts, scene schema, or repair policy.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any


def _reasoning_input_item(item: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a completed output reasoning item to a stateless input item.

    The Responses API returns a ``status`` field on reasoning output items,
    but that field is output metadata.  The gateway used by the Astra route
    rejects it when the item is replayed (``input[n].status``).  Keep the
    encrypted reasoning payload and stable item identity while explicitly
    whitelisting input-safe fields; this avoids both the gateway error and the
    tempting but incorrect fallback of dropping all reasoning context.
    """
    if item.get("type") != "reasoning":
        return None
    allowed = ("id", "type", "summary", "content", "encrypted_content")
    converted = {
        key: item[key]
        for key in allowed
        if key in item and item[key] is not None
    }
    # A cached state may come from a partially streamed event.  Do not send
    # an empty placeholder; only complete items with encrypted reasoning (or
    # an explicit summary/content) are useful for a stateless continuation.
    if not converted.get("encrypted_content") and not converted.get("summary") and not converted.get("content"):
        return None
    return converted


def responses_input(messages: list[dict[str, Any]], reasoning: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        if role == "tool":
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"],
                          "output": str(message.get("content") or "")})
            continue
        calls = message.get("tool_calls") or []
        if calls and reasoning:
            for cached in reasoning.get(calls[0]["id"], []):
                converted_reasoning = _reasoning_input_item(cached)
                if converted_reasoning is not None:
                    items.append(converted_reasoning)
        content = message.get("content")
        if content:
            if isinstance(content, str):
                converted: Any = content
            else:
                converted = []
                for part in content:
                    if part.get("type") == "text":
                        converted.append({"type": "output_text" if role == "assistant" else "input_text",
                                          "text": part["text"]})
                    elif part.get("type") == "image_url":
                        image = part["image_url"]
                        converted.append({"type": "input_image", "image_url": image["url"],
                                          **({"detail": image["detail"]} if image.get("detail") else {})})
                    else:
                        raise ValueError(f"Unsupported Responses content: {part.get('type')}")
            items.append({"role": role, "content": converted})
        for call in calls:
            items.append({"type": "function_call", "call_id": call["id"],
                          "name": call["function"]["name"], "arguments": call["function"]["arguments"]})
    return items


def request_astra(agent: Any, tools: list[dict[str, Any]], system: str, output_budget: int) -> Any:
    compatibility_path = agent.run_dir / "astra_transport_state.json"
    for attempt in range(3):
        try:
            return _request_once(agent, tools, system, output_budget)
        except Exception as exc:
            # An explicit HTTP 400 means the provider rejected the request
            # before generation. Some gateways cannot verify opaque reasoning
            # across upstream routes. Retain the exact visible tool history,
            # images and high reasoning effort, but omit that unverifiable
            # opaque state. This is not a replay of an ambiguous disconnect.
            rejected_reasoning = (getattr(exc, "status_code", None) == 400
                                  and "invalid_encrypted_content" in str(exc))
            if rejected_reasoning and not compatibility_path.exists() and attempt < 2:
                state = {"mode": "visible_tool_history", "reason": "provider_rejected_encrypted_reasoning"}
                tmp = compatibility_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(state), encoding="utf-8")
                tmp.replace(compatibility_path)
                agent.events.append("provider_reasoning_compatibility_recovery", {
                    "model": agent.model, "protocol": "responses", **state,
                    "visible_history_preserved": True})
                continue
            # The gateway can put an explicit provider rate-limit rejection
            # inside SSE (HTTP 200). This is distinct from an ambiguous dropped
            # stream, and is the only automatically replayed failure here.
            rate_limited = getattr(exc, "status_code", None) == 429 or "exceeded rate limit" in str(exc).lower()
            if not rate_limited or attempt == 2:
                raise
            delay = (30, 60)[attempt]
            agent.events.append("provider_rate_limit_backoff", {"model": agent.model,
                "attempt": attempt + 1, "seconds": delay, "protocol": "responses"})
            time.sleep(delay)
    raise AssertionError("unreachable")


def _request_once(agent: Any, tools: list[dict[str, Any]], system: str, output_budget: int) -> Any:
    from scientific_fig_agent.automation.sol_figure_agent_v3 import NativeChoice, NativeToolCall

    cache_path = agent.run_dir / "astra_reasoning_state.json"
    reasoning = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    compatibility_path = agent.run_dir / "astra_transport_state.json"
    transport_state = json.loads(compatibility_path.read_text()) if compatibility_path.is_file() else {}
    visible_history_only = transport_state.get("mode") == "visible_tool_history"
    if visible_history_only:
        reasoning = {}
    converted_tools = [{"type": "function", **tool["function"], "strict": False} for tool in tools]
    started = time.perf_counter()
    response = None
    # No automatic replay of an ambiguous timeout or stream disconnect. The
    # durable runner can report it instead of duplicating paid generation.
    client = agent.client.with_options(max_retries=0)
    effort = os.environ.get("SCIFIG_ASTRA_REASONING_EFFORT", "high").strip().lower()
    if effort not in {"low", "medium", "high", "xhigh", "max"}:
        effort = "high"
    from scientific_fig_agent.automation.evolution_runtime import route_for_phase
    route = getattr(agent, "_evolution_selected_route", None) or route_for_phase(agent._phase())
    if route and route["reasoning_effort"] != "inherit":
        effort = route["reasoning_effort"]
    tool_choice = route.get("tool_choice", "required") if route else "required"
    stream = client.responses.create(
        model=agent.model, instructions=system,
        input=responses_input(agent.messages, reasoning), tools=converted_tools,
        tool_choice=tool_choice, max_output_tokens=output_budget,
        reasoning={"effort": effort},
        stream=True, store=False, include=["reasoning.encrypted_content"],
    )
    first = True
    last_progress = started
    streamed_argument_chars = 0
    try:
        for event in stream:
            if first:
                agent.events.append("provider_first_chunk", {"phase": agent._phase(), "protocol": "responses",
                    "latency_seconds": round(time.perf_counter() - started, 3)})
                first = False
            if event.type == "error":
                error = event.model_dump()
                agent.events.append("provider_stream_error", {"protocol": "responses", "error": error})
                raise RuntimeError(f"Astra stream error: {error.get('code')}: {error.get('message')}")
            if event.type == "response.function_call_arguments.delta":
                streamed_argument_chars += len(getattr(event, "delta", "") or "")
            if time.perf_counter() - last_progress >= 30:
                agent.events.append("provider_stream_progress", {"protocol": "responses",
                    "phase": agent._phase(), "argument_chars": streamed_argument_chars,
                    "elapsed_seconds": round(time.perf_counter() - started, 1), "event_type": event.type})
                last_progress = time.perf_counter()
            if event.type in {"response.completed", "response.incomplete", "response.failed"}:
                response = event.response
    finally:
        stream.close()
    if response is None:
        raise RuntimeError("Astra Responses stream ended without a terminal response; not automatically replayed")
    raw = response.model_dump()
    usage = raw.get("usage") or {}
    latency = round(time.perf_counter() - started, 3)
    agent.ledger.add({"provider": "openai", "protocol": "responses", "model": agent.model,
        "reasoning_effort": effort,
        **({"policy_route": route, "tool_choice": tool_choice} if route else {}),
        "reasoning_replay": "visible_tool_history" if visible_history_only else "encrypted_context",
        "returned_model": raw.get("model"), "stage": f"v3.{agent._phase()}",
        "input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0),
        "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0),
        "cache_read_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens", 0),
        "latency_seconds": latency, "finish_reason": raw.get("status")})
    if raw.get("status") != "completed":
        raise RuntimeError(f"Astra response {raw.get('status')}: {raw.get('incomplete_details') or raw.get('error')}")
    calls = [NativeToolCall(id=item["call_id"], name=item["name"], arguments=item["arguments"])
             for item in raw.get("output", []) if item.get("type") == "function_call"]
    if not calls and tool_choice == "required":
        raise RuntimeError("Astra returned no tool call despite tool_choice=required")
    preserved = [item for item in raw.get("output", []) if item.get("type") == "reasoning"]
    if preserved and calls:
        reasoning[calls[0].id] = preserved
        cache_path.write_text(json.dumps(reasoning, ensure_ascii=False), encoding="utf-8")
    return NativeChoice(content=response.output_text or "", tool_calls=calls, finish_reason="tool_calls" if calls else "stop",
                        usage={"prompt_tokens": usage.get("input_tokens", 0),
                               "completion_tokens": usage.get("output_tokens", 0)})

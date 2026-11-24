from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _parse_json(text: str) -> dict[str, Any]:
    value = text.strip()
    if value.startswith("```"):
        value = value.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", value)
        if not match:
            raise ValueError("Model response did not contain a JSON object.")
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("Model response JSON must be an object.")
    return parsed


def _stage_from_prompt(prompt: str, prefix: str) -> str:
    upper = prompt.upper()
    for marker, label in (
        ("PASS 1", "regions"), ("PASS 2 REGION-ZOOM", "region_zoom"),
        ("PASS 2", "parts"), ("PASS 3", "connectors"),
        ("PASS 4", "layers"), ("PASS 5", "inventory_audit"),
        ("FINAL ACCEPTANCE", "acceptance"), ("VISUAL CRITIC", "visual_critic"),
        ("DECOMPOSITION AUDIT", "decomposition_audit"),
    ):
        if marker in upper:
            return f"{prefix}.{label}"
    return prefix


@dataclass
class UsageLedger:
    output: Path
    records: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.output.is_file() and not self.records:
            try:
                payload = json.loads(self.output.read_text(encoding="utf-8"))
                self.records = list(payload.get("calls", []))
            except (OSError, ValueError, TypeError):
                self.records = []

    def add(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        totals: dict[str, Any] = {
            "calls": len(self.records),
            "input_tokens": sum(int(item.get("input_tokens") or 0) for item in self.records),
            "output_tokens": sum(int(item.get("output_tokens") or 0) for item in self.records),
            "reasoning_tokens": sum(int(item.get("reasoning_tokens") or 0) for item in self.records),
            "cache_read_tokens": sum(int(item.get("cache_read_tokens") or 0) for item in self.records),
            "latency_seconds": round(sum(float(item.get("latency_seconds") or 0) for item in self.records), 3),
        }
        reported_costs = [item.get("reported_cost") for item in self.records if item.get("reported_cost") is not None]
        totals["reported_cost"] = round(sum(float(value) for value in reported_costs), 8) if reported_costs else None
        totals["cost_note"] = (
            "Exact monetary cost was not returned by the proxy; token usage is authoritative."
            if not reported_costs else "Summed from provider/proxy response metadata."
        )
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(
            json.dumps({"schema": "scientific_figure_model_usage/v1", "totals": totals, "calls": self.records},
                       indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


class AnthropicVisionJSONClient:
    def __init__(self, *, model_name: str, base_url: str, ledger: UsageLedger,
                 stage_prefix: str, timeout: int = 300, max_tokens: int = 128000) -> None:
        import anthropic

        key = os.environ.get("SCIFIG_API_KEY")
        if not key:
            raise RuntimeError("SCIFIG_API_KEY is not configured.")
        self.model_name = model_name
        self.ledger = ledger
        self.stage_prefix = stage_prefix
        self.max_tokens = max_tokens
        self.client = anthropic.Anthropic(base_url=base_url.rstrip("/"), api_key=key, timeout=timeout)

    @property
    def enabled(self) -> bool:
        return True

    def generate_json(self, prompt: str, images: list[tuple[str, Path]]) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for label, path in images:
            media_type = mimetypes.guess_type(path.name)[0] or "image/png"
            content.extend([
                {"type": "text", "text": label},
                {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                                "data": base64.b64encode(path.read_bytes()).decode("ascii")}},
            ])
        started = time.perf_counter()
        message = None
        last_error: Exception | None = None
        for allowed_output in dict.fromkeys((self.max_tokens, min(self.max_tokens, 64000))):
            try:
                message = self.client.messages.create(
                    model=self.model_name,
                    max_tokens=allowed_output,
                    temperature=0,
                    messages=[{"role": "user", "content": content}],
                )
                break
            except Exception as exc:
                last_error = exc
        if message is None:
            raise RuntimeError(f"Anthropic-compatible request failed: {last_error}") from last_error
        latency = time.perf_counter() - started
        text = "\n".join(str(block.text) for block in message.content if getattr(block, "type", "") == "text")
        usage = getattr(message, "usage", None)
        raw_usage = usage.model_dump() if hasattr(usage, "model_dump") else {}
        self.ledger.add({
            "provider": "anthropic", "model": self.model_name,
            "stage": _stage_from_prompt(prompt, self.stage_prefix),
            "input_tokens": raw_usage.get("input_tokens", 0),
            "output_tokens": raw_usage.get("output_tokens", 0),
            "cache_read_tokens": raw_usage.get("cache_read_input_tokens", 0),
            "cache_creation_tokens": raw_usage.get("cache_creation_input_tokens", 0),
            "reasoning_tokens": 0, "latency_seconds": round(latency, 3),
            "reported_cost": raw_usage.get("cost") or raw_usage.get("total_cost"),
            "stop_reason": getattr(message, "stop_reason", None),
        })
        return _parse_json(text)


class OpenAIVisionJSONClient:
    def __init__(self, *, model_name: str, base_url: str, ledger: UsageLedger,
                 stage_prefix: str, timeout: int = 300, reasoning_effort: str | None = None) -> None:
        from openai import OpenAI

        key = os.environ.get("SCIFIG_API_KEY")
        if not key:
            raise RuntimeError("SCIFIG_API_KEY is not configured.")
        self.model_name = model_name
        self.ledger = ledger
        self.stage_prefix = stage_prefix
        self.reasoning_effort = reasoning_effort
        self.applied_reasoning_effort = (
            None if reasoning_effort in (None, "", "none", "default") else reasoning_effort
        )
        self.client = OpenAI(base_url=base_url.rstrip("/"), api_key=key, timeout=timeout, max_retries=1)

    @property
    def enabled(self) -> bool:
        return True

    def generate_json(self, prompt: str, images: list[tuple[str, Path]]) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for label, path in images:
            media_type = mimetypes.guess_type(path.name)[0] or "image/png"
            content.extend([
                {"type": "text", "text": label},
                {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,"
                    + base64.b64encode(path.read_bytes()).decode("ascii")}},
            ])
        started = time.perf_counter()
        request_kwargs: dict[str, Any] = dict(
            model=self.model_name,
            messages=[{"role": "user", "content": content}],
        )
        if self.applied_reasoning_effort is not None:
            request_kwargs["extra_body"] = {"reasoning_effort": self.applied_reasoning_effort}
        response = self.client.chat.completions.create(**request_kwargs)
        latency = time.perf_counter() - started
        usage = response.usage
        raw_usage = usage.model_dump() if usage and hasattr(usage, "model_dump") else {}
        details = raw_usage.get("completion_tokens_details") or {}
        self.ledger.add({
            "provider": "openai", "model": self.model_name,
            "stage": _stage_from_prompt(prompt, self.stage_prefix),
            "reasoning_effort": self.reasoning_effort,
            "applied_reasoning_effort": self.applied_reasoning_effort,
            "input_tokens": raw_usage.get("prompt_tokens", 0),
            "output_tokens": raw_usage.get("completion_tokens", 0),
            "reasoning_tokens": details.get("reasoning_tokens", 0) or 0,
            "cache_read_tokens": (raw_usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
            "latency_seconds": round(latency, 3),
            "reported_cost": raw_usage.get("cost") or raw_usage.get("total_cost"),
            "finish_reason": response.choices[0].finish_reason,
        })
        return _parse_json(str(response.choices[0].message.content or ""))

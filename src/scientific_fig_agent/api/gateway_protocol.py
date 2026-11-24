from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


SUPPORTED_TEXT_PROTOCOLS = {
    "chat_completions",
    "responses",
    "anthropic_messages",
    "gemini_generate_content",
}


class GatewayRequestError(RuntimeError):
    """A gateway failure with enough structure to make retries safe."""

    def __init__(
        self,
        message: str,
        *,
        protocol: str,
        status: int | None = None,
        body: str = "",
        connection_error: bool = False,
    ) -> None:
        super().__init__(message)
        self.protocol = protocol
        self.status = status
        self.body = body
        self.connection_error = connection_error

    @property
    def allows_protocol_fallback(self) -> bool:
        """Fallback only when the request was rejected before generation.

        Timeouts, connection failures, rate limits and server failures can be
        ambiguous: replaying them through another endpoint may duplicate a paid
        generation.  Endpoint/schema rejections are safe to adapt.
        """

        return not self.connection_error and self.status in {400, 404, 405, 415, 422, 501}

    @property
    def allows_same_protocol_retry(self) -> bool:
        """Retry only failures that explicitly state generation never began."""

        lowered = self.body.lower()
        return self.status in {502, 503} and (
            "no available channel" in lowered
            or "temporarily unavailable" in lowered
            or "overloaded" in lowered
        )


@dataclass(frozen=True)
class GatewayTextResult:
    text: str
    model: str
    protocol: str
    usage: dict[str, Any]
    raw: dict[str, Any]
    attempted_protocols: tuple[str, ...]


def _strip_code_fence(value: str) -> str:
    text = value.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return text


def _data_image(path: Path) -> tuple[str, str]:
    media_type = mimetypes.guess_type(path.name)[0] or "image/png"
    return media_type, base64.b64encode(path.read_bytes()).decode("ascii")


def _normalize_chat_usage(protocol: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize reported counters; preserve conflicts instead of inventing zeros.

    Some Gemini Chat adapters emit zero Responses-style aliases alongside valid
    Chat counters. Only a complete, independently consistent Chat total permits
    ignoring those zero aliases. Completion already includes reasoning tokens.
    """
    issues: list[dict[str, Any]] = []
    fatal = False

    def count(key: str, source: dict[str, Any] = raw) -> int | None:
        nonlocal fatal
        value = source.get(key)
        if value is None:
            return None
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            issues.append({"code": "invalid_counter", "field": key})
            fatal = True
            return None
        return value

    chat_input, chat_output = count("prompt_tokens"), count("completion_tokens")
    native_input, native_output = count("input_tokens"), count("output_tokens")
    total = count("total_tokens")
    coherent_chat = (chat_input is not None and chat_output is not None
                     and total is not None and chat_input + chat_output == total)
    billing = raw.get("billing_usage")
    gemini = billing.get("gemini_usage_metadata") if isinstance(billing, dict) else None
    if isinstance(gemini, dict):
        gi, gt = count("promptTokenCount", gemini), count("totalTokenCount", gemini)
        gc, gr = count("candidatesTokenCount", gemini), count("thoughtsTokenCount", gemini)
        checks = [(gi, chat_input), (gt, total)]
        if gc is not None and gr is not None:
            checks.append((gc + gr, chat_output))
        subset_exceeds_completion = (chat_output is not None and
            any(value is not None and value > chat_output for value in (gc, gr)))
        if subset_exceeds_completion or any(a is not None and b is not None and a != b for a, b in checks):
            issues.append({"code": "conflicting_gemini_counters"})
            fatal = True
            coherent_chat = False

    def choose(primary: int | None, alias: int | None, field: str) -> int | None:
        nonlocal fatal
        if primary is None:
            return alias
        if alias is None or primary == alias:
            return primary
        if protocol == "chat_completions" and alias == 0 and primary > 0 and coherent_chat:
            issues.append({"code": "zero_alias_ignored", "field": field})
            return primary
        issues.append({"code": "conflicting_counter_aliases", "field": field})
        fatal = True
        return None

    if protocol == "chat_completions":
        inp = choose(chat_input, native_input, "input_tokens")
        out = choose(chat_output, native_output, "output_tokens")
    else:
        inp = choose(native_input, chat_input, "input_tokens")
        out = choose(native_output, chat_output, "output_tokens")
    if inp is None or out is None:
        issues.append({"code": "missing_token_usage"})
    if total is not None and inp is not None and out is not None and total != inp + out:
        issues.append({"code": "conflicting_total_tokens"})
        fatal = True
    if raw.get("usage_known") is False:
        issues.append({"code": "explicit_unknown_usage"})
        fatal = True
    if fatal:
        inp = out = None  # Existing cost readers must not price ambiguous values.
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": total,
            "usage_known": not fatal and inp is not None and out is not None,
            "normalization_diagnostics": issues, "raw": raw}


class GatewayProtocolClient:
    """Normalize the text/vision protocols exposed by the project gateway.

    This transport deliberately does not implement agent tool calls.  The V7
    controller keeps its already-validated streaming Chat Completions contract;
    this adapter is for direct baselines, critics and non-agent model calls.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        timeout: int = 300,
        protocol: str = "auto",
        max_same_protocol_retries: int = 2,
    ) -> None:
        normalized = base_url.rstrip("/")
        self.v1_base = normalized if normalized.endswith("/v1") else normalized + "/v1"
        self.root_base = self.v1_base[:-3]
        self.api_key = api_key or os.environ.get("SCIFIG_API_KEY")
        self.timeout = int(timeout)
        self.protocol = protocol or "auto"
        self.max_same_protocol_retries = max(0, int(max_same_protocol_retries))
        if self.protocol != "auto" and self.protocol not in SUPPORTED_TEXT_PROTOCOLS:
            raise ValueError(f"Unsupported gateway protocol: {self.protocol}")

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def _protocol_order(self, model: str) -> list[str]:
        override = os.environ.get("SCIFIG_TEXT_PROTOCOL", self.protocol).strip().lower()
        if override and override != "auto":
            if override not in SUPPORTED_TEXT_PROTOCOLS:
                raise ValueError(f"Unsupported SCIFIG_TEXT_PROTOCOL={override}")
            return [override]
        lowered = model.lower()
        if lowered.startswith("claude"):
            return ["anthropic_messages", "chat_completions"]
        if lowered.startswith("gemini"):
            return ["gemini_generate_content", "chat_completions"]
        # This gateway's documented examples use Chat Completions for Sol.
        return ["chat_completions", "responses"]

    def _url(self, protocol: str, model: str) -> str:
        if protocol == "chat_completions":
            return self.v1_base + "/chat/completions"
        if protocol == "responses":
            return self.v1_base + "/responses"
        if protocol == "anthropic_messages":
            return self.v1_base + "/messages"
        if protocol == "gemini_generate_content":
            return self.root_base + f"/v1beta/models/{model}:generateContent"
        raise ValueError(protocol)

    def _post(self, protocol: str, model: str, body: dict[str, Any]) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("SCIFIG_API_KEY is not configured")
        request = Request(
            self._url(protocol, model),
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:2000]
            raise GatewayRequestError(
                f"Gateway {protocol} returned HTTP {exc.code}: {detail[:500]}",
                protocol=protocol,
                status=exc.code,
                body=detail,
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise GatewayRequestError(
                f"Could not reach gateway through {protocol}: {reason}",
                protocol=protocol,
                connection_error=True,
            ) from exc
        if not isinstance(payload, dict):
            raise GatewayRequestError(
                f"Gateway {protocol} returned a non-object JSON response",
                protocol=protocol,
                status=502,
            )
        return payload

    @staticmethod
    def _strict_reasoning_model(model: str) -> bool:
        """Models whose gateway contract rejects temperature and legacy max_tokens."""

        # The gateway exposes GPT-5 releases through the reasoning-model
        # contract: Chat Completions uses max_completion_tokens and both Chat
        # Completions/Responses reject temperature.  Keep this capability at
        # the model-family boundary so new GPT-5 point releases inherit it.
        return model.lower().startswith("gpt-5") or model.lower() == "gpt-6-astra"

    @staticmethod
    def _openai_content(prompt: str, image_paths: Iterable[Path]) -> str | list[dict[str, Any]]:
        paths = list(image_paths)
        if not paths:
            return prompt
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for path in paths:
            media_type, encoded = _data_image(path)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{media_type};base64,{encoded}"},
            })
        return content

    @staticmethod
    def _anthropic_content(prompt: str, image_paths: Iterable[Path]) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for path in image_paths:
            media_type, encoded = _data_image(path)
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": encoded},
            })
        return content

    @staticmethod
    def _gemini_parts(prompt: str, image_paths: Iterable[Path]) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = [{"text": prompt}]
        for path in image_paths:
            media_type, encoded = _data_image(path)
            parts.append({"inlineData": {"mimeType": media_type, "data": encoded}})
        return parts

    def _body(
        self,
        protocol: str,
        *,
        model: str,
        system: str,
        prompt: str,
        image_paths: list[Path],
        max_tokens: int,
        temperature: float | None,
    ) -> dict[str, Any]:
        if protocol == "chat_completions":
            body: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": self._openai_content(prompt, image_paths)},
                ],
            }
            token_key = "max_completion_tokens" if self._strict_reasoning_model(model) else "max_tokens"
            body[token_key] = max_tokens
            if temperature is not None and not self._strict_reasoning_model(model):
                body["temperature"] = temperature
            return body
        if protocol == "responses":
            content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
            for path in image_paths:
                media_type, encoded = _data_image(path)
                content.append({
                    "type": "input_image",
                    "image_url": f"data:{media_type};base64,{encoded}",
                })
            body = {
                "model": model,
                "instructions": system,
                "input": [{"role": "user", "content": content}],
                "max_output_tokens": max_tokens,
            }
            if temperature is not None and not self._strict_reasoning_model(model):
                body["temperature"] = temperature
            return body
        if protocol == "anthropic_messages":
            body = {
                "model": model,
                "system": system,
                "messages": [{"role": "user", "content": self._anthropic_content(prompt, image_paths)}],
                "max_tokens": max_tokens,
            }
            if temperature is not None:
                body["temperature"] = temperature
            return body
        if protocol == "gemini_generate_content":
            generation: dict[str, Any] = {"maxOutputTokens": max_tokens}
            if temperature is not None:
                generation["temperature"] = temperature
            return {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": self._gemini_parts(prompt, image_paths)}],
                "generationConfig": generation,
            }
        raise ValueError(protocol)

    @staticmethod
    def _extract_text(protocol: str, payload: dict[str, Any]) -> str:
        if protocol == "chat_completions":
            content = payload["choices"][0]["message"].get("content")
            if isinstance(content, list):
                return "\n".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
            return str(content or "")
        if protocol == "responses":
            if payload.get("output_text") is not None:
                return str(payload["output_text"])
            chunks: list[str] = []
            for item in payload.get("output", []):
                for content in item.get("content", []) if isinstance(item, dict) else []:
                    if isinstance(content, dict) and content.get("text") is not None:
                        chunks.append(str(content["text"]))
            return "\n".join(chunks)
        if protocol == "anthropic_messages":
            return "\n".join(
                str(item.get("text") or "")
                for item in payload.get("content", [])
                if isinstance(item, dict) and item.get("type") == "text"
            )
        if protocol == "gemini_generate_content":
            chunks: list[str] = []
            for candidate in payload.get("candidates", []):
                for part in (candidate.get("content") or {}).get("parts", []):
                    if isinstance(part, dict) and part.get("text") is not None:
                        chunks.append(str(part["text"]))
            return "\n".join(chunks)
        raise ValueError(protocol)

    @staticmethod
    def _usage(protocol: str, payload: dict[str, Any]) -> dict[str, Any]:
        raw = payload.get("usage") or payload.get("usageMetadata") or {}
        if not isinstance(raw, dict):
            return {"input_tokens": None, "output_tokens": None, "total_tokens": None,
                    "usage_known": False, "raw": raw,
                    "normalization_diagnostics": [{"code": "invalid_usage_object"}]}
        if raw.get("usage_known") is False:
            return {"input_tokens": None, "output_tokens": None, "total_tokens": None,
                    "usage_known": False, "raw": raw,
                    "normalization_diagnostics": [{"code": "explicit_unknown_usage"}]}
        if protocol == "anthropic_messages":
            return {
                "input_tokens": raw.get("input_tokens"),
                "output_tokens": raw.get("output_tokens"),
                "raw": raw,
            }
        if protocol == "gemini_generate_content":
            return {
                "input_tokens": raw.get("promptTokenCount"),
                "output_tokens": raw.get("candidatesTokenCount"),
                "total_tokens": raw.get("totalTokenCount"),
                "raw": raw,
            }
        return _normalize_chat_usage(protocol, raw)

    def generate_text(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        image_paths: Iterable[Path] = (),
        max_tokens: int = 8192,
        temperature: float | None = 0.1,
    ) -> GatewayTextResult:
        paths = [Path(path) for path in image_paths]
        attempted: list[str] = []
        last_error: GatewayRequestError | None = None
        for protocol in self._protocol_order(model):
            attempted.append(protocol)
            retry_delays = (0, 2, 8)[: self.max_same_protocol_retries + 1]
            for retry_index, delay in enumerate(retry_delays):
                if delay:
                    time.sleep(delay)
                try:
                    payload = self._post(
                        protocol,
                        model,
                        self._body(
                            protocol,
                            model=model,
                            system=system,
                            prompt=prompt,
                            image_paths=paths,
                            max_tokens=max_tokens,
                            temperature=temperature,
                        ),
                    )
                    text = self._extract_text(protocol, payload)
                    if not text.strip():
                        raise GatewayRequestError(
                            f"Gateway {protocol} returned no text",
                            protocol=protocol,
                            status=502,
                        )
                    return GatewayTextResult(
                        text=text,
                        model=model,
                        protocol=protocol,
                        usage=self._usage(protocol, payload),
                        raw=payload,
                        attempted_protocols=tuple(attempted),
                    )
                except GatewayRequestError as exc:
                    last_error = exc
                    if exc.allows_same_protocol_retry and retry_index < self.max_same_protocol_retries:
                        continue
                    if not exc.allows_protocol_fallback:
                        raise
                    break
        assert last_error is not None
        raise last_error

    def generate_json(self, **kwargs: Any) -> tuple[dict[str, Any], GatewayTextResult]:
        result = self.generate_text(**kwargs)
        value = json.loads(_strip_code_fence(result.text))
        if not isinstance(value, dict):
            raise ValueError("Gateway response JSON must be an object")
        return value, result

    def generate_gemini_image(
        self,
        *,
        model: str,
        prompt: str,
        image_paths: Iterable[Path] = (),
        aspect_ratio: str = "3:2",
    ) -> dict[str, Any]:
        """Call Gemini's native multimodal endpoint and normalize image parts."""

        paths = [Path(path) for path in image_paths]
        payload = self._post(
            "gemini_generate_content",
            model,
            {
                "contents": [{"role": "user", "parts": self._gemini_parts(prompt, paths)}],
                "generationConfig": {
                    "responseModalities": ["TEXT", "IMAGE"],
                    "imageConfig": {"aspectRatio": aspect_ratio},
                },
            },
        )
        images: list[dict[str, str]] = []
        texts: list[str] = []
        for candidate in payload.get("candidates", []):
            for part in (candidate.get("content") or {}).get("parts", []):
                if not isinstance(part, dict):
                    continue
                if part.get("text") is not None:
                    texts.append(str(part["text"]))
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict) and inline.get("data"):
                    images.append({
                        "mime_type": str(inline.get("mimeType") or inline.get("mime_type") or "image/png"),
                        "data": str(inline["data"]),
                    })
        return {
            "images": images,
            "text": "\n".join(texts),
            "usage": self._usage("gemini_generate_content", payload),
        }

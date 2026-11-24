from __future__ import annotations

import base64
import http.client
import json
import math
import mimetypes
import os
import re
import signal
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from scientific_fig_agent.api.gateway_protocol import GatewayProtocolClient, GatewayRequestError


class ImageExecutionUncertain(RuntimeError):
    """A dispatched image request may still be executing or billable upstream."""

    _scifig_image_no_retry = True
    _scifig_image_execution_uncertain = True


class ImageRequestWindowExpired(RuntimeError):
    """No time remains for another image dispatch in the current attempt."""

    _scifig_image_no_retry = True
    _scifig_dispatch_attempted = False


class ImageResponseInvalid(RuntimeError):
    """The provider finished but did not return a complete decodable image."""


class ImageResponseRefused(RuntimeError):
    """A completed provider refusal is not a transport failure to replay."""

    _scifig_image_no_retry = True
    _scifig_output_failure = "output_refused"


def _image_refusal_evidence(finish_reason, refusal) -> dict[str, Any]:
    """Keep only bounded, credential-redacted provider refusal fields.

    Never include prompts, image bodies, provider URLs or arbitrary response
    objects. A missing refusal message remains unknown; content_filter alone
    does not establish a more specific policy reason.
    """
    def safe_text(value, maximum):
        if not isinstance(value, str):
            return None, False
        cleaned = value
        for name, secret in os.environ.items():
            if secret and any(part in name.upper() for part in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
                cleaned = cleaned.replace(secret, "[redacted]")
        cleaned = re.sub(r"(?i)bearer[ \t]+[A-Za-z0-9._~+/-]+", "Bearer [redacted]", cleaned)
        cleaned = re.sub(r"\b(?:sk|hf)[-_][A-Za-z0-9_-]{8,}", "[redacted]", cleaned)
        cleaned = re.sub(r"https?://[^\s]+", "[redacted_url]", cleaned)
        encoded = cleaned.encode("utf-8", errors="replace")
        return encoded[:maximum].decode("utf-8", errors="ignore"), len(encoded) > maximum
    finish, finish_truncated = safe_text(finish_reason, 128)
    text, text_truncated = safe_text(refusal, 4096)
    return {"schema": "scifig-image-provider-refusal/v1", "finish_reason": finish,
            "refusal_text": text, "refusal_text_available": isinstance(refusal, str),
            "finish_reason_truncated": finish_truncated, "refusal_text_truncated": text_truncated,
            "specific_policy_reason_verified": False,
            "automatic_retry_eligible": False, "provider_response_complete": True}


def _uncertain_image_error(error: BaseException) -> bool:
    """Do not turn interrupted responses into another paid generation.

    Wrappers retain their cause, so this also covers stdlib, OpenAI and native
    SDK errors without depending on optional provider packages being installed.
    Explicit pre-generation rejections may be retried, but a generic 5xx/408
    does not establish that generation never started.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "_scifig_image_execution_uncertain", False):
            return True
        status = getattr(current, "status_code", getattr(current, "status", getattr(current, "code", None)))
        if isinstance(status, int) and (status == 408 or status >= 500):
            detail = str(getattr(current, "body", "")) + " " + str(current)
            if status in {502, 503} and any(phrase in detail.lower() for phrase in (
                "no available channel", "temporarily unavailable", "overloaded",
            )):
                return False
            return True
        if isinstance(current, (TimeoutError, ConnectionError, http.client.IncompleteRead,
                                http.client.RemoteDisconnected, json.JSONDecodeError)):
            return True
        if type(current).__name__ in {
            "APITimeoutError", "APIConnectionError", "ReadTimeout", "WriteTimeout",
            "ConnectTimeout", "PoolTimeout", "ReadError", "WriteError", "ConnectError",
            "RemoteProtocolError", "ProtocolError", "DeadlineExceeded",
            "APIResponseValidationError", "ChunkedEncodingError",
        }:
            return True
        if isinstance(current, GatewayRequestError) and current.connection_error:
            return True
        if isinstance(current, URLError) and not isinstance(current, HTTPError):
            return True
        current = current.__cause__ or current.__context__
    return False


@contextmanager
def _wall_clock_deadline(seconds: float):
    """Interrupt one synchronous provider call at a real wall-clock deadline.

    Image generation runs in the main thread of an isolated case process. The
    SDK timeout is a socket timeout and may reset while data arrives, so it is
    insufficient as a total request bound.
    """
    duration = float(seconds)
    if duration <= 0:
        raise ValueError("Image request deadline must be positive")
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "setitimer"):
        yield
        return
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    started = time.monotonic()
    if previous_timer[0] > 0:
        duration = min(duration, previous_timer[0])

    def expired(_signum, _frame):
        raise TimeoutError(f"image request exceeded {duration:g}s wall-clock deadline")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, duration)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            # A nested image deadline cannot extend the enclosing case clock.
            remaining = max(0.0, previous_timer[0] - (time.monotonic() - started))
            signal.setitimer(signal.ITIMER_REAL, remaining, previous_timer[1])


class OpenAICompatibleClient:
    """Minimal stdlib client for the configured OpenAI-compatible proxy."""

    def __init__(self, api_config: dict[str, Any]) -> None:
        self.base_url = str(api_config["base_url"]).rstrip("/")
        self.chat_model = api_config["chat_model"]
        self.image_model = api_config["image_model"]
        self.timeout = int(api_config.get("timeout_seconds", 90))
        self.text_protocol = str(api_config.get("text_protocol", "auto"))
        # Opt-in only. Image calls remain the declared image tool; any text/VLM
        # planning through this adapter must use the experiment's phase route.
        self.policy_phase = api_config.get("policy_phase")
        self._image_clock = threading.local()
        self.fallback_image_model = api_config.get("fallback_image_model")

    @property
    def enabled(self) -> bool:
        return bool(os.environ.get("SCIFIG_API_KEY"))

    def _post_json(
        self,
        suffix: str,
        body: dict[str, Any],
        *,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        key = os.environ.get("SCIFIG_API_KEY")
        if not key:
            raise RuntimeError("SCIFIG_API_KEY is not set. Run offline or export the key in your shell.")
        normalized_suffix = suffix[3:] if self.base_url.endswith("/v1") and suffix.startswith("/v1/") else suffix
        request = Request(
            f"{self.base_url}{normalized_suffix}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=timeout or self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            raise RuntimeError(f"API returned HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:500]}") from exc
        except URLError as exc:
            raise RuntimeError(f"Could not reach model API: {exc.reason}") from exc

    def chat_text(self, system: str, user: str, *, temperature: float = 0.2) -> str:
        if self.policy_phase:
            return self._policy_chat(system, user, temperature=temperature)
        result = self._text_client().generate_text(
            model=self.chat_model,
            system=system,
            prompt=user,
            temperature=temperature,
        )
        self.last_text_generation = {
            "model": result.model,
            "protocol": result.protocol,
            "attempted_protocols": list(result.attempted_protocols),
            "usage": result.usage,
        }
        return result.text

    def chat_json(self, system: str, user: str) -> dict[str, Any]:
        if self.policy_phase:
            return self._policy_chat(system, user, temperature=0.15, json_response=True)
        text = self.chat_text(system, user, temperature=0.15).strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        return json.loads(text)

    def chat_vision_json(self, system: str, user: str, image_path: Path) -> dict[str, Any]:
        if self.policy_phase:
            return self._policy_chat(system, user, image_paths=[image_path], temperature=0.1, json_response=True)
        result = self._text_client().generate_text(
            model=self.chat_model,
            system=system,
            prompt=user,
            image_paths=[image_path],
            temperature=0.1,
        )
        self.last_text_generation = {
            "model": result.model,
            "protocol": result.protocol,
            "attempted_protocols": list(result.attempted_protocols),
            "usage": result.usage,
        }
        text = result.text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        return json.loads(text)

    def chat_vision_text(
        self,
        system: str,
        user: str,
        image_paths: list[Path],
        *,
        temperature: float = 0.1,
        max_tokens: int = 50000,
    ) -> str:
        """Return free-form multimodal text from one or more local images.

        High-fidelity SVG reconstruction needs the model to return XML rather
        than JSON.  Keeping this adapter beside ``chat_vision_json`` avoids
        leaking provider-specific payload construction into the renderer.
        """
        if self.policy_phase:
            return self._policy_chat(system, user, image_paths=image_paths, temperature=temperature, max_tokens=max_tokens)
        annotated_user = user + "\n\n" + "\n".join(
            f"Reference image {index + 1}: {path.name}" for index, path in enumerate(image_paths)
        )
        result = self._text_client(timeout=max(300, self.timeout)).generate_text(
            model=self.chat_model,
            system=system,
            prompt=annotated_user,
            image_paths=image_paths,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self.last_text_generation = {
            "model": result.model,
            "protocol": result.protocol,
            "attempted_protocols": list(result.attempted_protocols),
            "usage": result.usage,
        }
        return result.text

    def _policy_chat(self, system: str, user: str, *, image_paths=(), temperature=0.1,
                     max_tokens=8192, json_response=False):
        """The sketch Figure Level planner is a real, metered authoring call.

        Do not let the default config chat_model bypass a fixed-Qwen condition.
        Legacy clients without policy_phase keep their existing transport.
        """
        from openai import OpenAI
        from scientific_fig_agent.automation.evolution_runtime import apply_request_policy
        from scientific_fig_agent.automation.evolution_phase_experience import PHASES, observed_json_request
        if self.policy_phase not in PHASES:
            raise ValueError("Unknown internal planning phase")
        content = [{"type": "text", "text": user}]
        for path in image_paths:
            path = Path(path)
            mime = mimetypes.guess_type(path.name)[0] or "image/png"
            content.append({"type": "image_url", "image_url": {
                "url": f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")}})
        request = {"model": self.chat_model, "messages": [{"role": "system", "content": system},
                   {"role": "user", "content": content}], "temperature": temperature, "max_tokens": max_tokens}
        apply_request_policy(request, self.policy_phase)
        client = OpenAI(base_url=self.base_url, api_key=os.environ.get("SCIFIG_API_KEY"),
                        timeout=max(300, self.timeout), max_retries=0)
        def parse(text):
            if not json_response:
                return text
            text = text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            return json.loads(text)
        response, parsed = observed_json_request(client, request, self.policy_phase, parse,
            stage="sketch_figure_level_plan" if self.policy_phase == "preflight_content" else self.policy_phase)
        usage = getattr(response, "usage", None)
        self.last_text_generation = {"model": request["model"], "protocol": "chat_completions",
            "attempted_protocols": ["chat_completions"],
            "usage": usage.model_dump() if hasattr(usage, "model_dump") else usage or {}}
        return parsed

    def _text_client(self, *, timeout: int | None = None) -> GatewayProtocolClient:
        return GatewayProtocolClient(
            base_url=self.base_url,
            api_key=os.environ.get("SCIFIG_API_KEY"),
            timeout=timeout or self.timeout,
            protocol=self.text_protocol,
        )

    @property
    def image_size_affects_request(self) -> bool:
        # This chat route sends prompt + references only. Trying another size
        # would repeat the exact request; native/images routes really use it.
        return os.environ.get("SCIFIG_IMAGE_PROTOCOL", "auto").strip().lower() != "chat_completions"

    def _image_request_budget(self) -> dict[str, Any]:
        from scientific_fig_agent.api.internal_json_transport import internal_request_deadline

        configured = float(os.environ.get("SCIFIG_IMAGE_TIMEOUT_SECONDS", self.timeout))
        if not math.isfinite(configured) or configured <= 0:
            raise ValueError("Invalid image request timeout")
        budget = internal_request_deadline("image_generation")
        from scientific_fig_agent.api.completion_wait import completion_wait_policy
        wait = completion_wait_policy()
        if wait is not None:
            return {**budget, "timeout_seconds": wait.image_response_seconds,
                    "configured_image_timeout_seconds": configured,
                    "timeout_basis": "completion_wait_image_response_window"}
        # An explicit legacy timeout remains supported when there is no case
        # clock. A managed case also observes its delivery reserve and 300s cap.
        duration = configured if budget["source"] == "legacy_request_cap" else min(
            configured, 300.0, float(budget["timeout_seconds"])
        )
        return {**budget, "timeout_seconds": duration, "configured_image_timeout_seconds": configured}

    def _image_request_timeout(self) -> float:
        deadline = getattr(self._image_clock, "deadline", None)
        if deadline is None:
            return self._image_request_budget()["timeout_seconds"]
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ImageRequestWindowExpired("Image request window exhausted before dispatch")
        return remaining

    def _image_sdk(self, client: Any) -> Any:
        # Reused legacy SDK clients must not reset the original timeout for a
        # later protocol fallback. The client belongs to this image attempt.
        client.timeout = self._image_request_timeout()
        return client

    @staticmethod
    def _raise_if_image_replay_unsafe(error: Exception) -> None:
        if getattr(error, "_scifig_dispatch_attempted", None) is False or getattr(error, "_scifig_image_no_retry", False):
            raise error
        if _uncertain_image_error(error):
            raise ImageExecutionUncertain(
                "Image response interrupted; execution/billing unknown and may continue upstream; automatic replay disabled"
            ) from error

    def generate_image(
        self,
        prompt: str,
        destination: Path,
        *,
        size: str = "1536x1024",
        reference_paths: list[Path] | None = None,
        background: str | None = None,
    ) -> Path:
        """Generate an image with bounded, observable attempts.

        Image generation is the flaky boundary in the harness.  The previous
        implementation delegated retries inconsistently to the SDK (usually
        one retry) and could leave a partial file at the canonical path.  Each
        attempt now writes a private temporary file and only promotes a valid
        image atomically.  ``SCIFIG_IMAGE_RETRIES`` can lower/raise the bound
        for controlled experiments; the product default is three attempts.
        Interruptions and uncertain execution consume one attempt and stop.
        """
        from scientific_fig_agent.api.request_replay import bounded_replay_enabled, active_replay_profile, V2_PROFILE
        if background is not None:
            if active_replay_profile() != V2_PROFILE or background not in {"transparent", "opaque", "auto"}:
                raise ValueError("Explicit image background requires a valid bounded_replay_v2 setting")
        if bounded_replay_enabled(self.base_url):
            return self._generate_replay_image(prompt, destination, size=size, reference_paths=reference_paths,
                                               background=background)
        try:
            retry_limit = max(1, int(os.environ.get("SCIFIG_IMAGE_RETRIES", "3")))
        except ValueError:
            retry_limit = 3
        # An explicit experiment gateway already owns the two-credential
        # rejection boundary. Do not multiply that policy by another outer
        # retry loop after both credentials have been attempted.
        if os.environ.get("SCIFIG_RETRY_OWNER") == "gateway":
            retry_limit = 1
        destination = Path(destination)
        from scientific_fig_agent.api.image_receipts import start_image_attempt, ImageReceiptPersistenceError
        aggregate: list[dict[str, Any]] = []
        last_error: Exception | None = None
        for attempt in range(1, retry_limit + 1):
            # Fail before opening a paid-attempt receipt when the case window
            # has already been reserved for mechanical delivery.
            self.last_image_generation = {
                "model": self.image_model, "retry_limit": retry_limit,
                "completed_attempt": None, "attempt_history": aggregate,
            }
            budget_started = time.monotonic()
            budget = self._image_request_budget()
            attempt_deadline = budget_started + budget["timeout_seconds"]
            temporary = destination.with_name(
                f".{destination.stem}.attempt-{attempt}{destination.suffix or '.png'}"
            )
            temporary.unlink(missing_ok=True)
            receipt = start_image_attempt(destination, model=self.image_model, size=size,
                                          attempt=attempt, retry_limit=retry_limit)
            # Never inherit the preceding attempt's known token usage.
            self.last_image_generation = {}
            previous_deadline = getattr(self._image_clock, "deadline", None)
            self._image_clock.deadline = attempt_deadline
            try:
                with _wall_clock_deadline(self._image_request_timeout()):
                    result = self._generate_image_once(
                        prompt, temporary, size=size, reference_paths=reference_paths,
                    )
                if not result.is_file() or result.stat().st_size == 0:
                    raise RuntimeError("image backend returned an empty image")
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(result, destination)
                attempt_record = dict(getattr(self, "last_image_generation", {}) or {})
                aggregate.append({"attempt": attempt, "status": "success", **attempt_record})
                self.last_image_generation = {
                    **attempt_record,
                    "retry_limit": retry_limit,
                    "completed_attempt": attempt,
                    "attempt_history": aggregate,
                }
                if receipt is not None:
                    receipt.record.update({"effective_timeout_seconds": budget["timeout_seconds"],
                                           **({"wait_policy": budget["wait_policy"]} if budget.get("wait_policy") else {}),
                                           "execution_outcome": "response_completed",
                                           "upstream_may_still_be_running": False})
                    receipt.finish("completed", metadata=self.last_image_generation, artifact=destination)
                return destination
            except ImageReceiptPersistenceError:
                # Never bill a redraw because durable accounting failed.
                raise
            except Exception as exc:
                last_error = exc
                attempt_record = dict(getattr(self, "last_image_generation", {}) or {})
                uncertain = _uncertain_image_error(exc) or (
                    temporary.is_file() and temporary.stat().st_size > 0
                )
                no_retry = uncertain or getattr(exc, "_scifig_image_no_retry", False) or (
                    getattr(exc, "_scifig_dispatch_attempted", None) is False
                )
                outcome = {
                    "effective_timeout_seconds": budget["timeout_seconds"],
                    **({"wait_policy": budget["wait_policy"]} if budget.get("wait_policy") else {}),
                    "execution_outcome": "unknown" if uncertain else "failed",
                    "upstream_may_still_be_running": True if uncertain else None,
                    "automatic_retry_eligible": not no_retry,
                }
                attempt_record.update(outcome)
                aggregate.append({
                    "attempt": attempt, "status": "failed",
                    "error": str(exc)[:500], **attempt_record,
                })
                if receipt is not None:
                    # Safe scalar extension fields survive the receipt's
                    # sanitized metadata merge; no prompts or error bodies.
                    receipt.record.update(outcome)
                    if isinstance(exc, ImageResponseRefused):
                        receipt.record["provider_refusal"] = attempt_record.get("provider_refusal")
                    receipt.finish("failed", metadata=attempt_record, error=exc)
                if no_retry:
                    self.last_image_generation = {
                        **attempt_record, "model": self.image_model, "retry_limit": retry_limit,
                        "completed_attempt": None, "attempt_history": aggregate,
                    }
                    if uncertain and not isinstance(exc, ImageExecutionUncertain):
                        raise ImageExecutionUncertain(
                            "Image response interrupted; execution/billing unknown and may continue upstream; automatic replay disabled"
                        ) from exc
                    raise
            finally:
                self._image_clock.deadline = previous_deadline
                temporary.unlink(missing_ok=True)
        self.last_image_generation = {
            "model": self.image_model,
            "retry_limit": retry_limit,
            "completed_attempt": None,
            "attempt_history": aggregate,
        }
        raise RuntimeError(
            f"image generation failed after {retry_limit} bounded attempts: {last_error}"
        ) from last_error

    def _generate_replay_image(self, prompt, destination, *, size, reference_paths, background=None):
        """Three primary sends, then one explicitly configured image fallback.

        Each send has its own durable receipt and a full response window. A
        failed response can still be billable. Only a verified complete image
        replaces the destination; partially received images are discarded.
        Language routing and the enclosing physical-call budget are unchanged.
        """
        from PIL import Image
        from scientific_fig_agent.api.request_replay import (
            active_replay_profile, V2_PROFILE, new_retry_group, retry_headers, retryable_image_error,
        )
        from scientific_fig_agent.api.image_receipts import start_image_attempt, ImageReceiptPersistenceError
        if os.environ.get("SCIFIG_IMAGE_PROTOCOL", "auto").strip().lower() != "chat_completions":
            raise ValueError("bounded_replay_v1 images require the explicit chat_completions route")
        profile = active_replay_profile()
        fallback = os.environ.get("SCIFIG_IMAGE_FALLBACK_MODEL", self.fallback_image_model or "")
        if not isinstance(fallback, str) or (fallback and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}", fallback)):
            raise ValueError("Invalid explicitly configured image fallback model")
        if profile == V2_PROFILE and fallback not in {"", "gpt-image-2"}:
            raise ValueError("bounded_replay_v2 requires the explicitly authorized gpt-image-2 fallback")
        models = [(self.image_model, 3)]
        if fallback and fallback != self.image_model:
            models.append((fallback, 1))
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        history = []
        maximum = sum(limit for _, limit in models)
        last_error = None
        original_model = getattr(self._image_clock, "actual_model", None)
        original_headers = getattr(self._image_clock, "replay_headers", None)
        original_deadline = getattr(self._image_clock, "deadline", None)
        original_background = getattr(self._image_clock, "background", None)
        self._image_clock.background = background
        try:
            for model, limit in models:
                group = new_retry_group()
                for model_attempt in range(1, limit + 1):
                    number = len(history) + 1
                    # Re-read the case clock for every paid send. The proxy
                    # separately reserves and enforces the physical-call cap.
                    budget = self._image_request_budget()
                    self._image_clock.deadline = time.monotonic() + budget["timeout_seconds"]
                    self._image_clock.actual_model = model
                    self._image_clock.replay_headers = retry_headers(group, model_attempt, kind="image")
                    temporary = destination.with_name(f".{destination.stem}.replay-{group}-{number}.png")
                    receipt = start_image_attempt(destination, model=model, size=size,
                                                  attempt=number, retry_limit=maximum)
                    routing = {"retry_profile": profile, "retry_group": group,
                               "retry_attempt": model_attempt,
                               "retry_route": self._image_clock.replay_headers["X-Scifig-Retry-Route"],
                               "requested_image_model": self.image_model, "resolved_image_model": model,
                               "possible_duplicate_billing": number > 1}
                    if background is not None:
                        routing["requested_image_background"] = background
                    self.last_image_generation = {"model": model, **routing}
                    try:
                        with _wall_clock_deadline(self._image_request_timeout()):
                            result = self._generate_image_once(prompt, temporary, size=size, reference_paths=reference_paths)
                        try:
                            with Image.open(result) as image:
                                image.verify()
                        except (OSError, ValueError, SyntaxError) as invalid_image:
                            raise ImageResponseInvalid("Provider returned an invalid or truncated image") from invalid_image
                        metadata = {**self.last_image_generation, "model": model, **routing,
                                    "effective_timeout_seconds": budget["timeout_seconds"],
                                    "execution_outcome": "response_completed", "upstream_may_still_be_running": False}
                        # Accounting failure cannot authorize another paid send.
                        if receipt is not None:
                            receipt.record.update(routing)
                            receipt.record.update(execution_outcome="response_completed",
                                                  upstream_may_still_be_running=False)
                            receipt.finish("completed", metadata=metadata, artifact=result)
                        os.replace(result, destination)
                        history.append({"attempt": number, "status": "success", **metadata})
                        self.last_image_generation = {**metadata, "retry_limit": maximum,
                            "completed_attempt": number, "attempt_history": history,
                            "prior_execution_or_billing_unknown": any(x.get("execution_outcome") == "unknown" for x in history)}
                        return destination
                    except ImageReceiptPersistenceError:
                        raise
                    except Exception as exc:
                        last_error = exc
                        uncertain = _uncertain_image_error(exc) or temporary.exists()
                        eligible = retryable_image_error(exc, profile=profile)
                        if (model_attempt == 2 and limit == 3
                                and getattr(exc, "status_code", None) == 409
                                and "retry_group_primary_credential_unavailable" in str(getattr(exc, "body", ""))):
                            # The original key was definitively rejected and
                            # disabled. The gateway authorizes only the fixed
                            # third (alternate-key) route; no physical send was
                            # made for this unavailable same-key attempt.
                            eligible = True
                            uncertain = False
                            routing["route_skipped_without_dispatch"] = True
                        if (model_attempt == 3 and len(models) > 1 and model == self.image_model
                                and getattr(exc, "status_code", None) == 409
                                and "retry_group_alternate_credential_unavailable" in str(getattr(exc, "body", ""))):
                            # A known-disabled alternate key cannot be paid
                            # again. The configured backup model may still use
                            # the other, available key in its own fixed group.
                            eligible = True
                            uncertain = False
                            routing["route_skipped_without_dispatch"] = True
                        # A local image decoder failure after a complete
                        # response is also eligible; never promote corrupt data.
                        if isinstance(exc, (ImageResponseInvalid, json.JSONDecodeError)):
                            eligible = True
                        metadata = {**self.last_image_generation, "model": model, **routing,
                            "effective_timeout_seconds": budget["timeout_seconds"],
                            "execution_outcome": "unknown" if uncertain else "failed",
                            "upstream_may_still_be_running": uncertain,
                            "automatic_retry_eligible": bool(eligible and number < maximum)}
                        history.append({"attempt": number, "status": "failed", "error_type": type(exc).__name__, **metadata})
                        if receipt is not None:
                            receipt.record.update({**routing, "execution_outcome": metadata["execution_outcome"],
                                "upstream_may_still_be_running": uncertain,
                                "automatic_retry_eligible": metadata["automatic_retry_eligible"]})
                            if isinstance(exc, ImageResponseRefused):
                                receipt.record["provider_refusal"] = metadata.get("provider_refusal")
                            receipt.finish("failed", metadata=metadata, error=exc)
                        self.last_image_generation = {**metadata, "retry_limit": maximum,
                            "completed_attempt": None, "attempt_history": history}
                        if not eligible:
                            raise
                    finally:
                        temporary.unlink(missing_ok=True)
            unknown = any(x.get("execution_outcome") == "unknown" for x in history)
            error = (ImageExecutionUncertain("All bounded image attempts failed; earlier execution/billing may remain unknown")
                     if unknown else RuntimeError("All bounded image attempts failed with recorded rejections or invalid responses"))
            error._scifig_retry_exhausted = True
            raise error from last_error
        finally:
            self._image_clock.actual_model = original_model
            self._image_clock.replay_headers = original_headers
            self._image_clock.deadline = original_deadline
            self._image_clock.background = original_background

    def _generate_image_once(
        self,
        prompt: str,
        destination: Path,
        *,
        size: str,
        reference_paths: list[Path] | None,
    ) -> Path:
        key = os.environ.get("SCIFIG_API_KEY")
        if not key:
            raise RuntimeError("SCIFIG_API_KEY is not set.")
        self.last_image_generation = {
            "model": getattr(self._image_clock, "actual_model", None) or self.image_model,
            "size": size,
            "reference_count": len(reference_paths or []),
            "method": None,
            "attempts": [],
        }
        image_protocol = os.environ.get("SCIFIG_IMAGE_PROTOCOL", "auto").strip().lower()
        actual_model = self.last_image_generation["model"]
        from scientific_fig_agent.api.request_replay import active_replay_profile, V2_PROFILE
        if actual_model == "gpt-image-2" and active_replay_profile() == V2_PROFILE:
            return self._generate_image2_once(prompt, destination, size=size,
                                              reference_paths=reference_paths or [])
        if image_protocol == "chat_completions":
            from openai import OpenAI

            # Explicit gateway route: one visible request per outer attempt,
            # with no native/images endpoint fallback or hidden SDK retries.
            options = {}
            if getattr(self._image_clock, "replay_headers", None):
                options["default_headers"] = self._image_clock.replay_headers
            with OpenAI(base_url=self.base_url, api_key=key,
                        timeout=self._image_request_timeout(), max_retries=0, **options) as client:
                saved = self._generate_chat_image(
                    client, prompt, destination, reference_paths or [],
                )
            if saved is None:
                raise ImageResponseInvalid("Chat image response contained no downloadable image")
            self.last_image_generation["method"] = "chat_completions"
            return saved
        if self.image_model.lower().startswith("gemini") and image_protocol == "gemini_sdk":
            try:
                return self._generate_gemini_sdk_image(
                    prompt,
                    destination,
                    size=size,
                    reference_paths=reference_paths or [],
                )
            except Exception as exc:
                self._record_attempt("gemini_official_sdk", exc)
                self._raise_if_image_replay_unsafe(exc)
                raise RuntimeError(f"Gemini official SDK image generation failed: {exc}") from exc
        if self.image_model.lower().startswith("gemini") and image_protocol in {"auto", "gemini_native"}:
            try:
                # GatewayProtocolClient historically rounds its timeout down
                # to an integer. Never turn a sub-second remainder into zero.
                remaining = self._image_request_timeout()
                if remaining < 1:
                    raise ImageRequestWindowExpired("No native image request window remains")
                native = self._text_client(timeout=remaining).generate_gemini_image(
                    model=self.image_model,
                    prompt=prompt,
                    image_paths=reference_paths or [],
                    aspect_ratio=self._aspect_ratio(size),
                )
                if native["images"]:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(base64.b64decode(native["images"][0]["data"]))
                    self.last_image_generation.update({
                        "method": "gemini_native_generate_content",
                        "usage": native.get("usage", {}),
                    })
                    return destination
                self._record_attempt("gemini_native_generate_content", "no inline image in response")
            except Exception as exc:
                self._record_attempt("gemini_native_generate_content", exc)
                self._raise_if_image_replay_unsafe(exc)
                # An explicit protocol selection is a reproducibility lock, not
                # a request to silently change the provider contract.
                if image_protocol == "gemini_native" or (
                    isinstance(exc, GatewayRequestError) and not exc.allows_protocol_fallback
                ):
                    raise
        sdk_client: Any | None = None
        try:
            from openai import OpenAI

            sdk_client = OpenAI(
                base_url=self.base_url,
                api_key=key,
                timeout=self._image_request_timeout(),
                # The harness owns the visible three-attempt policy. Hidden
                # SDK retries would otherwise turn it into six requests.
                max_retries=0,
            )
            if reference_paths:
                try:
                    handles = [path.open("rb") for path in reference_paths]
                    try:
                        response = self._image_sdk(sdk_client).images.edit(
                            model=self.image_model,
                            image=handles,
                            prompt=prompt,
                            size=size,
                            n=1,
                            input_fidelity="high",
                        )
                    finally:
                        for handle in handles:
                            handle.close()
                    saved = self._save_images_response(response, destination)
                    if saved:
                        self.last_image_generation["method"] = "images_edit_with_references"
                        return saved
                    self._record_attempt("images_edit_with_references", "no image in response")
                except Exception as exc:
                    self._record_attempt("images_edit_with_references", exc)
                    self._raise_if_image_replay_unsafe(exc)
            response = self._image_sdk(sdk_client).images.generate(
                model=self.image_model,
                prompt=prompt,
                size=size,
                n=1,
            )
            self._record_image_response(response)
            item = response.data[0]
            encoded = getattr(item, "b64_json", None)
            if encoded:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(base64.b64decode(encoded))
                self.last_image_generation["method"] = "images_api"
                return destination
            url = getattr(item, "url", None)
            if url:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with urlopen(url, timeout=self._image_request_timeout()) as response_stream:
                    destination.write_bytes(response_stream.read())
                self.last_image_generation["method"] = "images_api_url"
                return destination
        except Exception as exc:
            self._record_attempt("images_api", exc)
            self._raise_if_image_replay_unsafe(exc)

        if sdk_client is not None:
            if reference_paths:
                try:
                    saved = self._generate_chat_image(
                        sdk_client,
                        prompt,
                        destination,
                        reference_paths,
                    )
                    if saved:
                        self.last_image_generation["method"] = "chat_completion_with_references"
                        return saved
                    self._record_attempt("chat_completion_with_references", "no image in response")
                except Exception as exc:
                    self._record_attempt("chat_completion_with_references", exc)
                    self._raise_if_image_replay_unsafe(exc)
            try:
                completion = self._image_sdk(sdk_client).chat.completions.create(
                    model=self.image_model,
                    messages=[{"role": "user", "content": prompt}],
                )
                self._record_image_response(completion)
                content = str(completion.choices[0].message.content or "")
                saved = self._save_image_content(content, destination)
                if saved:
                    self.last_image_generation["method"] = "chat_completion"
                    return saved
            except Exception as exc:
                self._record_attempt("chat_completion", exc)
                self._raise_if_image_replay_unsafe(exc)

        try:
            data = self._post_json("/v1/images/generations", {
                "model": self.image_model,
                "prompt": prompt,
                "size": size,
                "n": 1,
            }, timeout=self._image_request_timeout())
            self._record_image_response(data)
            encoded = data["data"][0].get("b64_json")
            if encoded:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(base64.b64decode(encoded))
                self.last_image_generation["method"] = "stdlib_images_api"
                return destination
        except (RuntimeError, KeyError, ValueError) as exc:
            self._raise_if_image_replay_unsafe(exc)
        raise RuntimeError("The configured image model returned no downloadable image.")

    def _generate_gemini_sdk_image(
        self,
        prompt: str,
        destination: Path,
        *,
        size: str,
        reference_paths: list[Path],
    ) -> Path:
        """Generate through Google's official SDK with one bounded request."""
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        try:
            from google import genai
            from google.genai import types
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("google-genai and Pillow are required for gemini_sdk") from exc

        contents: list[Any] = [prompt]
        for path in reference_paths:
            with Image.open(path) as image:
                contents.append(image.convert("RGB").copy())
        client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(
                timeout=max(1, int(self._image_request_timeout() * 1000)),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        response = client.models.generate_content(
            model=self.image_model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"],
                image_config=types.ImageConfig(aspect_ratio=self._aspect_ratio(size)),
            ),
        )
        for part in response.parts or []:
            inline = getattr(part, "inline_data", None)
            data = getattr(inline, "data", None) if inline else None
            if data:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(bytes(data))
                usage = getattr(response, "usage_metadata", None)
                self.last_image_generation.update({
                    "method": "gemini_official_sdk",
                    "usage": usage.model_dump(mode="json") if usage else {},
                })
                return destination
        raise RuntimeError("Gemini official SDK returned no inline image")

    @staticmethod
    def _aspect_ratio(size: str) -> str:
        try:
            width_text, height_text = size.lower().split("x", 1)
            width, height = int(width_text), int(height_text)
        except (ValueError, TypeError):
            return "3:2"
        ratio = width / max(1, height)
        choices = {
            "1:1": 1.0,
            "4:3": 4 / 3,
            "3:2": 3 / 2,
            "16:9": 16 / 9,
            "21:9": 21 / 9,
            "3:4": 3 / 4,
            "2:3": 2 / 3,
            "9:16": 9 / 16,
        }
        return min(choices, key=lambda key: abs(choices[key] - ratio))

    def _record_attempt(self, method: str, error: Any) -> None:
        message = str(error).replace(os.environ.get("SCIFIG_API_KEY", ""), "[redacted]")
        self.last_image_generation.setdefault("attempts", []).append(
            {"method": method, "error": message[:500]}
        )

    def _record_image_response(self, response: Any) -> None:
        """Capture optional provider receipts without changing image requests.

        Image token modalities and unpriced/absent usage are retained verbatim;
        no text-token price or zero-dollar charge is invented for an image.
        Metadata capture must not turn an otherwise successful image into a retry.
        """
        if not hasattr(self, "last_image_generation"):
            self.last_image_generation = {}
        try:
            raw = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
            usage = raw.model_dump() if hasattr(raw, "model_dump") else raw if isinstance(raw, dict) else None
            usage = json.loads(json.dumps(usage)) if usage is not None else None
            request_id = response.get("_request_id") if isinstance(response, dict) else getattr(response, "_request_id", None)
            response_id = response.get("id") if isinstance(response, dict) else getattr(response, "id", None)
            receipt = {"usage": usage, "usage_reported": usage is not None,
                       "provider_request_id": request_id if isinstance(request_id, str) else None,
                       "provider_response_id": response_id if isinstance(response_id, str) else None}
            self.last_image_generation.update(receipt)
            self.last_image_generation.setdefault("response_receipts", []).append(receipt)
        except (AttributeError, TypeError, ValueError):
            # Old gateways may expose non-serializable optional SDK metadata.
            # Preserve rendering behavior and mark the receipt unavailable.
            self.last_image_generation["usage"] = None
            self.last_image_generation["usage_reported"] = False

    def _generate_image2_once(self, prompt, destination, *, size, reference_paths):
        """Exactly one native Image 2 request; references stay in images.edit.

        This endpoint switch is the declared fallback step, not an implicit
        protocol retry. A failed edit never silently degrades to generation
        without its references. No language model is replaced by this method.
        """
        from openai import OpenAI
        from contextlib import ExitStack
        # Validate our adapter's arguments before a physical send. Never keep
        # re-sending a known malformed size or an unsupported optional knob.
        if size not in {"1024x1024", "1536x1024", "1024x1536", "auto"}:
            raise ValueError("Image 2 fallback requires a supported explicit size")
        options = {"model": "gpt-image-2", "prompt": prompt, "size": size, "n": 1,
                   "output_format": "png"}
        if getattr(self._image_clock, "background", None) is not None:
            options["background"] = self._image_clock.background
        headers = getattr(self._image_clock, "replay_headers", None)
        sdk_options = {"default_headers": headers} if headers else {}
        with OpenAI(base_url=self.base_url, api_key=os.environ["SCIFIG_API_KEY"],
                    timeout=self._image_request_timeout(), max_retries=0, **sdk_options) as client:
            if reference_paths:
                with ExitStack() as stack:
                    handles = [stack.enter_context(Path(path).open("rb")) for path in reference_paths]
                    response = client.images.edit(image=handles, **options)
                method = "images_edit_with_references"
            else:
                response = client.images.generate(**options)
                method = "images_api"
            saved = self._save_images_response(response, destination)
        if saved is None:
            raise ImageResponseInvalid("Image 2 response contained no downloadable image")
        self.last_image_generation.update(model="gpt-image-2", method=method,
            image_protocol="images_edit" if reference_paths else "images_generate",
            reference_count=len(reference_paths))
        return saved

    def _save_images_response(self, response: Any, destination: Path) -> Path | None:
        self._record_image_response(response)
        item = response.data[0]
        encoded = getattr(item, "b64_json", None)
        if encoded:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(base64.b64decode(encoded))
            return destination
        url = getattr(item, "url", None)
        if url:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(url, timeout=self._image_request_timeout()) as response_stream:
                destination.write_bytes(response_stream.read())
            return destination
        return None

    def _generate_chat_image(
        self,
        client: Any,
        prompt: str,
        destination: Path,
        reference_paths: list[Path],
    ) -> Path | None:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for index, path in enumerate(reference_paths):
            media_type = mimetypes.guess_type(path.name)[0] or "image/png"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            content.extend([
                {"type": "text", "text": f"Reference image {index + 1}"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{media_type};base64,{encoded}"},
                },
            ])
        completion = self._image_sdk(client).chat.completions.create(
            model=getattr(self._image_clock, "actual_model", None) or self.image_model,
            messages=[{"role": "user", "content": content}],
        )
        self._record_image_response(completion)
        if getattr(self._image_clock, "replay_headers", None):
            choice = completion.choices[0]
            if (getattr(choice, "finish_reason", None) in {"content_filter", "refusal"}
                    or getattr(choice.message, "refusal", None)):
                evidence = _image_refusal_evidence(getattr(choice, "finish_reason", None),
                    getattr(choice.message, "refusal", None))
                self.last_image_generation["provider_refusal"] = evidence
                error = ImageResponseRefused("Provider refused image generation under its safety policy")
                error._scifig_image_failure = {"failure_class": "image_response_refused",
                    "provider_refusal": evidence, "operation_complete": False,
                    "execution_outcome": "failed", "automatic_retry_eligible": False}
                raise error
        return self._save_image_content(
            str(completion.choices[0].message.content or ""),
            destination,
        )

    def _save_image_content(self, content: str, destination: Path) -> Path | None:
        data_match = re.search(r"data:image/[^;]+;base64,([A-Za-z0-9+/=]+)", content)
        if data_match:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(base64.b64decode(data_match.group(1)))
            return destination
        url_match = re.search(r"https?://[^\\s)\\]>'\"]+", content)
        if url_match:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(url_match.group(0), timeout=self._image_request_timeout()) as response:
                destination.write_bytes(response.read())
            return destination
        return None

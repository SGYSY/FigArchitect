"""Single-workflow transport for the editable figure harness.

The worker receives only a short-lived loopback credential. User-configured
provider keys remain in the gateway process; each accepted call is sent once.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import base64
import binascii
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import httpx
from PIL import Image


CHAT_PATH = "/v1/chat/completions"
ICON_PATH = "/v1/local-icon/generate"
IMAGE_MODEL = "Qwen/Qwen-Image-2.1"
MAX_CHAT_BYTES = 64 * 1024 * 1024
MAX_IMAGE_BYTES = 24 * 1024 * 1024
MAX_IMAGE_JSON = 36 * 1024 * 1024
ICON_PREFIX = "Create one publication-quality academic scientific icon representing "
ICON_SUFFIX = "No words, letters, numbers, labels, arrows, frames, panels, charts, legends or captions."
WHOLE_FIGURE = re.compile(
    r"\b(?:whole|entire|complete|full)[ -]+(?:figure|diagram|pipeline|architecture)"
    r"|\b(?:poster|infographic|multi[ -]panel|presentation slide)\b", re.I
)
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "input_tokens", "output_tokens", "total_tokens")


@dataclass(frozen=True)
class GatewaySession:
    base_url: str
    api_key: str = field(repr=False)
    ledger_path: Path
    image_ledger_path: Path
    env: dict[str, str] = field(repr=False)


class _LocalError(ValueError):
    def __init__(self, status, code):
        super().__init__(code)
        self.status = status
        self.code = code


def _endpoint(value: str, suffix: str) -> str:
    parsed = urlsplit(value)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or "\\" in value):
        raise ValueError("Provider URL must be HTTP(S) without credentials, query or fragment")
    path = parsed.path.rstrip("/")
    if not path.endswith(suffix):
        path = (path or "/v1") + suffix
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _encoded(value) -> bytes:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode()


def _atomic_write(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_object(path: Path) -> dict:
    obj = json.loads(path.read_bytes())
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def _usage(body) -> dict:
    if not isinstance(body, dict) or not isinstance(body.get("usage"), dict):
        return {}
    return {name: value for name, value in body["usage"].items()
            if name in TOKEN_FIELDS and type(value) is int and value >= 0}


def _bounded_response(response, limit):
    content = bytearray()
    for chunk in response.iter_bytes():
        content.extend(chunk)
        if len(content) > limit:
            raise ValueError("Provider response exceeded the configured byte limit")
    return bytes(content)


def _provider_status(status: int, body: bytes, *, icon: bool) -> str:
    if status in {401, 403}:
        return "authentication_rejected"
    if status in {400, 404, 405, 422}:
        return "request_rejected"
    if status == 429:
        if icon:
            try:
                obj = json.loads(body)
                error = obj.get("error", {})
                details = error if isinstance(error, dict) else {"message": error}
                code = str(details.get("code", "")).lower()
                message = str(details.get("message", "")).lower()
                if not obj.get("data") and not obj.get("job_id") and (
                    "media adapter capacity exhausted" in message
                    or code in {"media_adapter_capacity_exhausted", "media_capacity_exhausted"}
                ):
                    return "definite_capacity_rejection"
            except (AttributeError, ValueError, UnicodeError):
                pass
        return "rate_limited_unknown"
    return "transport_unknown"


def _decode_icon(body: dict) -> tuple[bytes, dict]:
    images = body.get("data")
    if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], dict):
        raise ValueError("Expected exactly one image")
    item = images[0]
    content = item.get("b64_json") or item.get("url")
    if not isinstance(content, str) or len(content) > MAX_IMAGE_JSON:
        raise ValueError("Invalid inline image payload")
    stated_mime = item.get("mime_type") or item.get("media_type")
    if content.startswith("data:"):
        prefix, content = content.split(",", 1)
        if prefix not in {"data:image/png;base64", "data:image/jpeg;base64"}:
            raise ValueError("Unsupported image data URI")
        declared_mime = prefix.split(":", 1)[1].split(";", 1)[0]
        if stated_mime not in (None, declared_mime):
            raise ValueError("Conflicting image type declarations")
        stated_mime = declared_mime
    if content.startswith(("http://", "https://")):
        raise ValueError("The icon endpoint must return inline image bytes")
    data = base64.b64decode(content, validate=True)
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Invalid image byte size")
    with Image.open(io.BytesIO(data)) as image:
        fmt = image.format
        width, height = image.size
        mime = {"PNG": "image/png", "JPEG": "image/jpeg"}.get(fmt)
        if not mime or stated_mime not in (None, mime) or width * height > 16_777_216:
            raise ValueError("Invalid icon image type or dimensions")
        image.verify()
    return data, {"format": fmt, "mime_type": mime, "width": width, "height": height}


def _validate_icon_request(run_dir: Path, body: dict) -> tuple[str, str]:
    from scientific_fig_agent.automation.sol_figure_agent_v10 import icon_generation_category_allowed

    required_fields = {"visual_slot_id", "asset_id", "prompt", "contract_sha256", "native_checkpoint_ready", "model"}
    if set(body) != required_fields or body["model"] != IMAGE_MODEL:
        raise ValueError("Icon route or model does not match the bound workflow")
    if not isinstance(body["asset_id"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,120}", body["asset_id"]):
        raise ValueError("Invalid asset identifier")
    contract_bytes = (run_dir / "figure_contract.json").read_bytes()
    if hashlib.sha256(contract_bytes).hexdigest() != body["contract_sha256"]:
        raise ValueError("Saved contract changed")
    contract = json.loads(contract_bytes)
    slots = [slot for slot in contract.get("visual_slots", [])
             if isinstance(slot, dict) and slot.get("id") == body["visual_slot_id"]]
    if len(slots) != 1:
        raise ValueError("One saved visual slot is required")
    slot = slots[0]
    if (slot.get("strategy") != "image2_icon" or not icon_generation_category_allowed(slot)
            or slot.get("reference_crop_bbox") is not None
            or slot.get("read_unit") != "whole_semantic_token"
            or WHOLE_FIGURE.search(str(slot.get("concept", "")))):
        raise ValueError("Only saved local semantic icons may use the image provider")
    checkpoint = run_dir / "scene_drafts/native_checkpoint.json"
    if body["native_checkpoint_ready"] is not True or _read_object(checkpoint).get("ready") is not True:
        raise ValueError("A saved editable native scene is required before requesting an icon")
    prompt = body["prompt"]
    if (not isinstance(prompt, str) or not 0 < len(prompt) <= 12_000
            or not prompt.startswith(ICON_PREFIX) or ICON_SUFFIX not in prompt):
        raise ValueError("The harness's single-icon prompt is required")
    identity = [slot.get("family_key"), slot.get("variant_key")]
    if any(not isinstance(part, str) or not part.strip() for part in identity):
        raise ValueError("The icon slot needs an explicit family and variant")
    return hashlib.sha256(_encoded(identity)).hexdigest(), prompt


class _Gateway:
    def __init__(self, run_dir, ledger_dir, controller, image, max_controller_requests):
        self.run_dir = run_dir
        self.job_id = run_dir.name
        self.ledger_path = ledger_dir / f"{self.job_id}.json"
        self.icon_path = ledger_dir / "image_receipts.json"
        self.ledger_dir = ledger_dir
        self.controller_url, self.controller_key, self.controller_model, self.controller_requested_model = controller
        self.image_url, self.image_key, self.image_model = image
        self.nonce = secrets.token_urlsafe(32)
        self.max_controller_requests = max_controller_requests
        self.lock = threading.Lock()
        self.ledger = _read_object(self.ledger_path) if self.ledger_path.exists() else {
            "schema": "scientific_figure_model_usage/v1", "job_id": self.job_id, "calls": []
        }
        self.icons = _read_object(self.icon_path) if self.icon_path.exists() else {"icons": {}}
        if self.ledger.get("job_id") != self.job_id or not isinstance(self.ledger.get("calls"), list):
            raise ValueError("Invalid gateway ledger binding")
        _atomic_write(self.ledger_path, _encoded(self.ledger))
        _atomic_write(self.icon_path, _encoded(self.icons))

    def start_chat(self, wire):
        digest = hashlib.sha256(wire).hexdigest()
        with self.lock:
            if len(self.ledger["calls"]) >= self.max_controller_requests:
                raise _LocalError(429, "controller_request_limit")
            if any(row.get("request_sha256") == digest and (
                row.get("status") == "started" or row.get("outcome") in {"transport_unknown", "rate_limited_unknown"}
            ) for row in self.ledger["calls"]):
                raise _LocalError(409, "identical_controller_request_has_unknown_execution")
            row = {
                "job_id": self.job_id, "request_id": uuid4().hex, "path": CHAT_PATH,
                "model": self.controller_model, "requested_model": self.controller_requested_model,
                "request_sha256": digest,
                "status": "started", "started_at": time.time(), "usage_known": False,
            }
            self.ledger["calls"].append(row)
            _atomic_write(self.ledger_path, _encoded(self.ledger))
        return row

    def finish_chat(self, row, *, status, outcome, usage, http_status):
        with self.lock:
            input_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
            output_tokens = usage.get("completion_tokens", usage.get("output_tokens"))
            row.update(status=status, outcome=outcome, finished_at=time.time(), http_status=http_status,
                       usage=usage or None, input_tokens=input_tokens, output_tokens=output_tokens,
                       usage_known=input_tokens is not None and output_tokens is not None)
            _atomic_write(self.ledger_path, _encoded(self.ledger))

    def icon_result(self, client, body):
        if self.image_url is None:
            raise _LocalError(403, "image_provider_not_configured")
        try:
            identity, prompt = _validate_icon_request(self.run_dir, body)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
            raise _LocalError(403, "invalid_saved_icon_slot_or_checkpoint") from None
        image_payload = {"model": self.image_model, "prompt": prompt, "n": 1,
                         "size": "1024x1024", "response_format": "b64_json"}
        wire = _encoded(image_payload)
        digest = hashlib.sha256(wire).hexdigest()
        destination = self.ledger_dir / f"icon-{identity}.bin"
        with self.lock:
            previous = self.icons["icons"].get(identity)
            if previous is not None:
                if previous.get("request_sha256") != digest:
                    raise _LocalError(409, "icon_slot_bound_to_original_request")
                if previous.get("status") != "completed":
                    # A dispatch persisted as started may already have executed upstream.
                    return {"status": "transport_unknown" if previous["status"] == "started" else previous["status"]}
                raw = destination.read_bytes()
                if hashlib.sha256(raw).hexdigest() != previous["image_sha256"]:
                    raise _LocalError(409, "saved_icon_integrity_error")
                return {**previous, "b64_json": base64.b64encode(raw).decode()}
            if len(self.icons["icons"]) >= 2:
                raise _LocalError(429, "two_local_icon_limit")
            receipt = {"request_id": uuid4().hex, "request_sha256": digest, "status": "started",
                       "receipt_path": str(self.icon_path), "actual_model": self.image_model,
                       "started_at": time.time()}
            self.icons["icons"][identity] = receipt
            _atomic_write(self.icon_path, _encoded(self.icons))

        result = {"status": "transport_unknown", "http_status": None}
        encoded = None
        headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
        if self.image_key:
            headers["Authorization"] = f"Bearer {self.image_key}"
        try:
            with client.stream("POST", self.image_url, headers=headers, content=wire) as response:
                result["http_status"] = response.status_code
                upstream_body = _bounded_response(response, MAX_IMAGE_JSON)
                if response.status_code == 200:
                    obj = json.loads(upstream_body)
                    if not isinstance(obj, dict):
                        raise ValueError("Expected a provider reply object")
                    raw, metadata = _decode_icon(obj)
                    _atomic_write(destination, raw)
                    encoded = base64.b64encode(raw).decode()
                    result.update(status="completed", image_sha256=hashlib.sha256(raw).hexdigest(),
                                  image_path=str(destination), metadata=metadata, usage=_usage(obj) or None)
                else:
                    result["status"] = _provider_status(response.status_code, upstream_body, icon=True)
        except (httpx.HTTPError, OSError, ValueError, TypeError, AttributeError, binascii.Error,
                Image.DecompressionBombError, RecursionError):
            pass  # Preserve the unknown outcome. A second call must not replay it.
        finally:
            with self.lock:
                receipt.update(result, finished_at=time.time())
                _atomic_write(self.icon_path, _encoded(self.icons))
        return {**receipt, **({"b64_json": encoded} if encoded is not None else {})}


def _handler(gateway: _Gateway, client: httpx.Client):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _headers(self, status, media_type, length=None):
            self.send_response(status)
            self.send_header("Content-Type", media_type)
            self.send_header("Connection", "close")
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.end_headers()
            self.close_connection = True

        def _json(self, status, result):
            body = _encoded(result)
            try:
                self._headers(status, "application/json", len(body))
                self.wfile.write(body)
            except OSError:
                pass

        def _error(self, status, code):
            self._json(status, {"error": {"type": "local_gateway", "code": code, "message": code}})

        def _payload(self, limit):
            length_headers = self.headers.get_all("Content-Length", [])
            if self.headers.get("Transfer-Encoding") or len(length_headers) != 1:
                raise _LocalError(400, "one_content_length_required")
            try:
                length = int(length_headers[0])
                if not 0 < length <= limit:
                    raise ValueError()
                wire = self.rfile.read(length)
                obj = json.loads(wire)
                if len(wire) != length or not isinstance(obj, dict):
                    raise ValueError()
                return wire, obj
            except (OSError, ValueError, RecursionError):
                raise _LocalError(400, "invalid_json_request") from None

        def do_POST(self):
            self.connection.settimeout(15)
            if self.path not in {CHAT_PATH, ICON_PATH}:
                return self._error(403, "path_not_allowed")
            auth = self.headers.get("Authorization", "")
            if not secrets.compare_digest(auth.encode(), f"Bearer {gateway.nonce}".encode()):
                return self._error(401, "invalid_loopback_credential")
            try:
                wire, obj = self._payload(16_384 if self.path == ICON_PATH else MAX_CHAT_BYTES)
                if self.path == ICON_PATH:
                    self._json(200, gateway.icon_result(client, obj))
                else:
                    if obj.get("model") != gateway.controller_requested_model:
                        raise _LocalError(403, "controller_model_not_allowed")
                    if gateway.controller_requested_model != gateway.controller_model:
                        wire = _encoded({**obj, "model": gateway.controller_model})
                    self._chat(wire)
            except _LocalError as exc:
                self._error(exc.status, exc.code)
            except OSError:
                self._error(503, "gateway_io_error")

        def _chat(self, wire):
            row = gateway.start_chat(wire)
            usage, status, outcome, http_status, sent_headers = {}, "failed", "transport_unknown", None, False
            headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
            if gateway.controller_key:
                headers["Authorization"] = f"Bearer {gateway.controller_key}"
            try:
                with client.stream("POST", gateway.controller_url, headers=headers, content=wire) as response:
                    http_status = response.status_code
                    if http_status != 200:
                        body = _bounded_response(response, 65_536)
                        outcome = _provider_status(http_status, body, icon=False)
                        status = "rejected" if outcome in {"authentication_rejected", "request_rejected"} else "failed"
                        self._error(http_status if 400 <= http_status < 600 else 502, outcome)
                        return
                    media = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                    if media == "text/event-stream":
                        sent_headers = True
                        usage, terminal = self._stream(response)
                        if terminal:
                            status, outcome = "completed", "completed"
                    else:
                        data = _bounded_response(response, MAX_CHAT_BYTES)
                        obj = json.loads(data)
                        if not isinstance(obj, dict):
                            raise ValueError("Expected a JSON chat response object")
                        usage = _usage(obj)
                        if obj.get("error"):
                            self._error(502, "upstream_reported_error")
                            return
                        status, outcome = "completed", "completed"
                        try:
                            self._headers(200, "application/json", len(data))
                            self.wfile.write(data)
                        except OSError:
                            pass
            except (httpx.HTTPError, ValueError, UnicodeError, RecursionError):
                if not sent_headers:
                    self._error(502, "controller_execution_unknown")
            finally:
                gateway.finish_chat(row, status=status, outcome=outcome, usage=usage, http_status=http_status)

        def _stream(self, response):
            connected, total, terminal = True, 0, False
            usage = {}
            pending = bytearray()
            try:
                self._headers(200, "text/event-stream")
            except OSError:
                connected = False
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > MAX_CHAT_BYTES:
                    raise ValueError("Chat stream exceeds the byte limit")
                if connected:
                    try:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    except OSError:
                        connected = False  # Continue collecting the upstream receipt.
                pending.extend(chunk)
                lines = pending.split(b"\n")
                pending = lines.pop()
                for line in lines:
                    if not line.startswith(b"data:"):
                        continue
                    event = line[5:].strip()
                    if event == b"[DONE]":
                        terminal = True
                        continue
                    try:
                        obj = json.loads(event)
                    except (ValueError, UnicodeError):
                        continue
                    usage.update(_usage(obj))
                    if isinstance(obj, dict) and isinstance(obj.get("choices"), list):
                        terminal |= any(isinstance(choice, dict) and choice.get("finish_reason") is not None
                                        for choice in obj["choices"])
            return usage, terminal

    return Handler


@contextmanager
def local_gateway(*, run_dir, controller_base_url, controller_api_key, controller_model,
                  controller_requested_model=None,
                  image_base_url=None, image_api_key=None, image_model=IMAGE_MODEL,
                  max_controller_requests=96, request_timeout=300, resume=False):
    """Start an authenticated server on an ephemeral loopback port for one run.

    Base URLs may end in ``/v1`` or the complete API path. Receipts go in an
    adjacent ``<run>.gateway`` folder so the worker's output directory remains
    empty until the harness claims it. No browser or provider SDK is launched.
    """
    if controller_api_key is not None and not isinstance(controller_api_key, str):
        raise ValueError("The controller API key must be a string when configured")
    if not isinstance(controller_model, str) or not controller_model.strip():
        raise ValueError("An explicit controller model is required")
    if controller_requested_model is None:
        controller_requested_model = controller_model
    if not isinstance(controller_requested_model, str) or not controller_requested_model.strip():
        raise ValueError("The requested controller model identifier is invalid")
    if image_base_url is None and image_api_key:
        raise ValueError("An image API key requires an image provider URL")
    if image_base_url is not None and (
        not isinstance(image_base_url, str) or not image_base_url.strip()
        or (image_api_key is not None and not isinstance(image_api_key, str))
        or not isinstance(image_model, str) or not image_model.strip()
    ):
        raise ValueError("Set a valid image provider URL and model")
    if type(max_controller_requests) is not int or max_controller_requests < 1:
        raise ValueError("The controller request limit must be a positive integer")
    if not 0 < request_timeout <= 1200:
        raise ValueError("Request timeout must be in (0, 1200] seconds")
    controller_url = _endpoint(controller_base_url, "/chat/completions")
    image_url = _endpoint(image_base_url, "/images/generations") if image_base_url else None
    run_dir = Path(run_dir).resolve()
    ledger_dir = run_dir.with_name(f"{run_dir.name}.gateway")
    ledger_dir.mkdir(mode=0o700, parents=True, exist_ok=resume)
    binding_file = ledger_dir / "binding.json"
    binding = {"controller_route_sha256": hashlib.sha256(controller_url.encode()).hexdigest(),
               "image_route_sha256": hashlib.sha256(image_url.encode()).hexdigest() if image_url else None,
               "controller_model": controller_model, "controller_requested_model": controller_requested_model,
               "image_model": image_model, "run_dir": str(run_dir),
               "max_controller_requests": max_controller_requests}
    with (ledger_dir / "owner.lock").open("a") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("The gateway for this run is already active") from None
        if resume:
            if _read_object(binding_file) != binding:
                raise ValueError("A resumed gateway must keep the same provider routes, models, and limits")
        else:
            _atomic_write(binding_file, _encoded(binding))
        gateway = _Gateway(run_dir, ledger_dir, (controller_url, controller_api_key, controller_model, controller_requested_model),
                           (image_url, image_api_key, image_model), max_controller_requests)
        with httpx.Client(timeout=httpx.Timeout(request_timeout, connect=min(request_timeout, 15)),
                          follow_redirects=False, trust_env=False, transport=httpx.HTTPTransport(retries=0, trust_env=False)) as client:
            with ThreadingHTTPServer(("127.0.0.1", 0), _handler(gateway, client)) as server:
                # Drain finite receipt collection before releasing the owner lock.
                server.daemon_threads = False
                thread = threading.Thread(target=server.serve_forever, name="figarchitect-gateway", daemon=True)
                thread.start()
                base = f"http://127.0.0.1:{server.server_port}/v1"
                env = {"SCIFIG_API_BASE_URL": base, "SCIFIG_API_KEY": gateway.nonce,
                       "SCIFIG_PHYSICAL_LEDGER_PATH": str(gateway.ledger_path),
                       "SCIFIG_PHYSICAL_LEDGER_JOB_ID": gateway.job_id,
                       "SCIFIG_RETRY_OWNER": "gateway", "SCIFIG_REQUEST_RETRY": "strict_v1",
                       "SCIFIG_EXPERIMENT_GENERATION": "1"}
                try:
                    yield GatewaySession(base, gateway.nonce, gateway.ledger_path, gateway.icon_path, env)
                finally:
                    server.shutdown()
                    thread.join()

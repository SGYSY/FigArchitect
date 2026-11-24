"""Loopback-only transport checks with a fake model and a fake icon endpoint."""
import base64
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from threading import Thread

import httpx
from PIL import Image
import pytest

from scientific_fig_agent.local_gateway import IMAGE_MODEL, ICON_PREFIX, ICON_SUFFIX, local_gateway


@pytest.fixture
def fake_provider():
    calls = []
    image = BytesIO()
    Image.new("RGBA", (12, 12), (10, 25, 40, 255)).save(image, format="PNG")
    image_bytes = image.getvalue()

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers["Authorization"], payload))
            status, media = 200, "application/json"
            if self.path.endswith("/images/generations"):
                if "sample failure" in payload["prompt"]:
                    status, body = 500, {"error": {"message": "unknown provider outcome"}}
                else:
                    body = {"data": [{"b64_json": base64.b64encode(image_bytes).decode()}]}
            elif payload.get("messages") == [{"role": "user", "content": "simulate provider failure"}]:
                status, body = 500, {"error": {"message": "controller execution unknown"}}
            elif payload.get("stream"):
                media = "text/event-stream"
                body = b'data: {"choices":[{"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\ndata: [DONE]\n\n'
            else:
                body = {"choices": [{"message": {"content": "ok"}}],
                        "usage": {"prompt_tokens":3,"completion_tokens":1}}
            wire = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", media)
            self.send_header("Content-Length", str(len(wire)))
            self.end_headers()
            self.wfile.write(wire)

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/provider/v1", calls, image_bytes
        finally:
            server.shutdown()
            thread.join()


def _icon_request(run, prompt_subject="test tube", *, slot_id="icon1", category="semantic_pictogram"):
    scene = run / "scene_drafts"
    scene.mkdir(parents=True, exist_ok=True)
    (scene / "native_checkpoint.json").write_text('{"ready":true}')
    contract = {"visual_slots": [{"strategy":"image2_icon", "id":slot_id, "family_key":slot_id,
                                   "variant_key":"one", "category":category,
                                   "read_unit":"whole_semantic_token", "concept":prompt_subject}]}
    raw = json.dumps(contract).encode()
    (run / "figure_contract.json").write_bytes(raw)
    return {"model": IMAGE_MODEL, "visual_slot_id":slot_id, "asset_id":slot_id,
            "contract_sha256":sha256(raw).hexdigest(), "native_checkpoint_ready":True,
            "prompt":ICON_PREFIX + prompt_subject + ". " + ICON_SUFFIX}


def test_provider_boundary_and_streaming(tmp_path, fake_provider):
    base, calls, _ = fake_provider
    run = tmp_path / "run"
    with local_gateway(run_dir=run, controller_base_url=base, controller_api_key="fake-controller-secret",
                       controller_model="reader-model-alias", controller_requested_model="reader-model",
                       max_controller_requests=2) as gateway:
        assert "fake-controller-secret" not in repr(gateway)
        assert "fake-controller-secret" not in repr(gateway.env)
        assert not run.exists()  # The worker owns the output directory.
        endpoint = gateway.base_url + "/chat/completions"
        with httpx.Client(trust_env=False) as client:
            assert client.post(endpoint, json={"model":"reader-model"}).status_code == 401
            auth = {"Authorization": "Bearer " + gateway.api_key}
            assert client.post(endpoint, json={"model":"wrong"}, headers=auth).status_code == 403
            ordinary = client.post(endpoint, json={"model":"reader-model"}, headers=auth)
            assert ordinary.json()["choices"][0]["message"]["content"] == "ok"
            streaming = client.post(endpoint, json={"model":"reader-model", "stream":True}, headers=auth)
            assert streaming.headers["Content-Type"] == "text/event-stream"
            assert streaming.content.endswith(b"data: [DONE]\n\n")
            assert client.post(endpoint, json={"model":"reader-model"}, headers=auth).status_code == 429
    assert [path for path, _, _ in calls] == ["/provider/v1/chat/completions"] * 2
    assert all(auth == "Bearer fake-controller-secret" for _, auth, _ in calls)
    assert all(payload["model"] == "reader-model-alias" for _, _, payload in calls)
    ledger = gateway.ledger_path.read_text()
    assert "fake-controller-secret" not in ledger
    rows = json.loads(ledger)["calls"]
    assert all(row["requested_model"] == "reader-model" and row["model"] == "reader-model-alias" for row in rows)
    assert [(row["status"], row["input_tokens"], row["output_tokens"]) for row in rows] == [
        ("completed", 3, 1), ("completed", 5, 2)]


def test_icon_validation_completed_read_and_unknown_no_replay(tmp_path, fake_provider):
    base, calls, image = fake_provider
    run = tmp_path / "run"
    options = dict(run_dir=run, controller_base_url=base, controller_api_key="fake-controller-secret",
                   controller_model="reader-model", image_base_url=base + "/images/generations",
                   image_api_key="fake-image-secret", image_model="provider-icon-alias")
    with local_gateway(**options) as gateway, httpx.Client(trust_env=False) as client:
        endpoint = gateway.base_url + "/local-icon/generate"
        auth = {"Authorization": "Bearer " + gateway.api_key}
        forbidden = _icon_request(run, category="chart")
        assert client.post(endpoint, json=forbidden, headers=auth).status_code == 403
        image_call = _icon_request(run)
        success = client.post(endpoint, json=image_call, headers=auth).json()
        assert success["status"] == "completed"
        assert base64.b64decode(success["b64_json"]) == image
        assert success["image_sha256"] == sha256(image).hexdigest()
        assert client.post(endpoint, json=image_call, headers=auth).json()["request_id"] == success["request_id"]
        unknown_call = _icon_request(run, "sample failure", slot_id="icon2")
        assert client.post(endpoint, json=unknown_call, headers=auth).json()["status"] == "transport_unknown"
    with local_gateway(**options, resume=True) as resumed, httpx.Client(trust_env=False) as client:
        reply = client.post(resumed.base_url + "/local-icon/generate", json=unknown_call,
                            headers={"Authorization": "Bearer " + resumed.api_key})
        assert reply.json()["status"] == "transport_unknown"
    assert [(path, auth, payload["model"]) for path, auth, payload in calls] == [
        ("/provider/v1/images/generations", "Bearer fake-image-secret", "provider-icon-alias")] * 2
    assert "fake-image-secret" not in resumed.image_ledger_path.read_text()


def test_no_image_authentication_and_unknown_chat_replay(tmp_path, fake_provider):
    base, calls, _ = fake_provider
    run = tmp_path / "run"
    with local_gateway(run_dir=run, controller_base_url=base, controller_api_key="fake-controller-secret",
                       controller_model="reader-model", image_base_url=base) as gateway, httpx.Client(trust_env=False) as client:
        auth = {"Authorization": "Bearer " + gateway.api_key}
        chat = gateway.base_url + "/chat/completions"
        payload = {"model": "reader-model", "messages": [{"role": "user", "content": "simulate provider failure"}]}
        assert client.post(chat, json=payload, headers=auth).status_code == 500
        assert client.post(chat, json=payload, headers=auth).status_code == 409
        icon = client.post(gateway.base_url + "/local-icon/generate", json=_icon_request(run), headers=auth)
        assert icon.json()["status"] == "completed"
    assert [auth for _, auth, _ in calls] == ["Bearer fake-controller-secret", None]

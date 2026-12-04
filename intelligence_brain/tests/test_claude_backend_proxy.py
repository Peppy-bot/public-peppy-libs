"""The Claude backend proxy (scripts/claude_backend_proxy.py) against a fake
upstream on loopback: no network, no key of any provider."""

import http.client
import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "claude_backend_proxy.py"
_spec = importlib.util.spec_from_file_location("claude_backend_proxy", SCRIPT)
cbp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cbp)

TOKEN = "test-proxy-token-0123456789abcdef"
KEY = "sk-ant-test-key-fedcba9876543210"
IMAGE = "data:image/jpeg;base64," + "A" * 64
PROMPT = "Find every item on the table, secret-prompt-text"


class FakeUpstream:
    """An upstream on loopback that records each call and answers with
    the status and body the test sets."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.status = 200
        self.content_type = "application/json"
        self.delay_s = 0.0
        self.answer = {"id": "x", "choices": [{"message": {"role": "assistant", "content": "{}"}}], "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                time.sleep(fake.delay_s)
                fake.calls.append({"path": self.path, "authorization": self.headers.get("Authorization"), "body": json.loads(body)})
                raw = fake.answer if isinstance(fake.answer, bytes) else json.dumps(fake.answer).encode()
                self.send_response(fake.status)
                self.send_header("Content-Type", fake.content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1/chat/completions"
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def upstream():
    fake = FakeUpstream()
    yield fake
    fake.close()


@pytest.fixture
def log_path(tmp_path):
    return tmp_path / "proxy.jsonl"


def start(upstream_url: str, log_path: Path, models=None, timeout_s=cbp.UPSTREAM_TIMEOUT_S):
    proxy = cbp.Proxy(models or cbp.DEFAULT_MODELS, TOKEN, KEY, upstream_url, str(log_path), timeout_s)
    server = cbp.make_server(0, proxy)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    return server


@pytest.fixture
def proxy(upstream, log_path):
    server = start(upstream.url, log_path)
    yield server
    server.shutdown()
    server.server_close()


def request_body(model="claude-opus-5.5", **extra) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": IMAGE}}, {"type": "text", "text": PROMPT}]}],
        "reasoning_effort": "low",
        "response_format": {"type": "json_schema", "json_schema": {"name": "items", "schema": {"type": "object"}}},
    }
    body.update(extra)
    return body


def post(server, body, token=TOKEN, path="/v1/chat/completions"):
    connection = http.client.HTTPConnection(*server.server_address[:2], timeout=10)
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    connection.request("POST", path, body=json.dumps(body).encode(), headers=headers)
    response = connection.getresponse()
    status, content_type, raw = response.status, response.getheader("Content-Type"), response.read()
    connection.close()
    return status, content_type, raw


def log_lines(log_path: Path) -> list[dict]:
    return [json.loads(line) for line in log_path.read_text().splitlines()]


def test_binds_loopback_only(proxy):
    assert proxy.server_address[0] == "127.0.0.1"
    assert cbp.HOST == "127.0.0.1"


def test_renames_only_the_model_and_sends_the_anthropic_key(proxy, upstream, log_path):
    status, content_type, raw = post(proxy, request_body())
    assert status == 200
    assert content_type == "application/json"
    assert json.loads(raw) == upstream.answer
    [call] = upstream.calls
    assert call["path"] == "/v1/chat/completions"
    assert call["authorization"] == f"Bearer {KEY}"
    assert call["body"] == request_body(model="claude-opus-5-5")
    [line] = log_lines(log_path)
    assert line["model_asked"] == "claude-opus-5.5"
    assert line["model_sent"] == "claude-opus-5-5"
    assert line["status"] == 200
    assert line["usage"] == {"prompt_tokens": 11, "completion_tokens": 7}
    assert line["error"] is None
    assert isinstance(line["latency_s"], float)


def test_chat_completions_path_without_v1(proxy, upstream):
    status, _, _ = post(proxy, request_body(), path="/chat/completions")
    assert status == 200
    assert len(upstream.calls) == 1


def test_unknown_model_is_a_visible_404(proxy, upstream, log_path):
    status, _, raw = post(proxy, request_body(model="gemini-robotics-er-2-preview"))
    assert status == 404
    error = json.loads(raw)["error"]
    assert "gemini-robotics-er-2-preview" in error["message"]
    assert "not served by this proxy" in error["message"]
    assert error["code"] == "model_not_found"
    assert upstream.calls == []
    [line] = log_lines(log_path)
    assert line["status"] == 404 and line["model_asked"] == "gemini-robotics-er-2-preview" and line["model_sent"] is None


def test_the_anthropic_id_itself_is_not_served(proxy, upstream):
    """Only names in the map are served, not the ids they map to."""
    status, _, _ = post(proxy, request_body(model="claude-opus-5-5"))
    assert status == 404
    assert upstream.calls == []


def test_extra_map_entries(upstream, log_path):
    server = start(upstream.url, log_path, cbp.parse_map(["claude-fable-5=claude-fable-5-0"]))
    try:
        assert post(server, request_body(model="claude-fable-5"))[0] == 200
        assert post(server, request_body())[0] == 200
        assert [c["body"]["model"] for c in upstream.calls] == ["claude-fable-5-0", "claude-opus-5-5"]
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("token", [None, "wrong-token-0123456789abcdef", TOKEN + "x", ""])
def test_missing_or_wrong_token_is_401(proxy, upstream, log_path, token):
    status, _, raw = post(proxy, request_body(), token=token)
    assert status == 401
    assert json.loads(raw)["error"]["type"] == "authentication_error"
    assert upstream.calls == []
    assert log_lines(log_path)[0]["status"] == 401


def test_stream_is_refused(proxy, upstream):
    status, _, raw = post(proxy, request_body(stream=True))
    assert status == 400
    assert "stream" in json.loads(raw)["error"]["message"]
    assert upstream.calls == []


@pytest.mark.parametrize("status", [400, 404, 429, 500, 529])
def test_upstream_status_body_and_type_pass_through(proxy, upstream, log_path, status):
    upstream.status = status
    upstream.content_type = "application/json; charset=utf-8"
    upstream.answer = {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}
    got, content_type, raw = post(proxy, request_body())
    assert got == status
    assert content_type == "application/json; charset=utf-8"
    assert json.loads(raw) == upstream.answer
    [line] = log_lines(log_path)
    assert line["status"] == status
    assert line["error"] == f"HTTP {status}: slow down"


def test_non_json_upstream_body_passes_through(proxy, upstream):
    upstream.status = 503
    upstream.content_type = "text/html"
    upstream.answer = b"<html>down</html>"
    status, content_type, raw = post(proxy, request_body())
    assert (status, content_type, raw) == (503, "text/html", b"<html>down</html>")


def test_unreachable_upstream_is_502(log_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = start(f"http://127.0.0.1:{port}/v1/chat/completions", log_path)
    try:
        status, _, raw = post(server, request_body())
        assert status == 502
        assert json.loads(raw)["error"]["type"] == "upstream_unreachable"
        assert log_lines(log_path)[0]["status"] == 502
    finally:
        server.shutdown()
        server.server_close()


def test_slow_upstream_is_504(upstream, log_path):
    upstream.delay_s = 1.0
    server = start(upstream.url, log_path, timeout_s=0.2)
    try:
        status, _, raw = post(server, request_body())
        assert status == 504
        assert json.loads(raw)["error"]["type"] == "upstream_timeout"
        assert log_lines(log_path)[0]["status"] == 504
    finally:
        server.shutdown()
        server.server_close()


def test_log_has_no_key_token_image_or_prompt(proxy, upstream, log_path):
    post(proxy, request_body())
    post(proxy, request_body(), token="wrong-token-0123456789abcdef")
    upstream.status = 401
    upstream.answer = {"error": {"message": f"bad key {KEY} for {TOKEN}"}}
    post(proxy, request_body())
    text = log_path.read_text()
    assert len(text.splitlines()) == 3
    for secret in (KEY, TOKEN, IMAGE, "AAAAAAAA", PROMPT, "secret-prompt-text"):
        assert secret not in text
    assert "[redacted]" in log_lines(log_path)[2]["error"]


def test_health_needs_no_token(proxy):
    connection = http.client.HTTPConnection(*proxy.server_address[:2], timeout=10)
    connection.request("GET", "/health")
    response = connection.getresponse()
    assert response.status == 200
    assert json.loads(response.read()) == {"ok": True, "models": {"claude-opus-5.5": "claude-opus-5-5"}}
    connection.close()


def test_other_paths_are_404(proxy, upstream):
    assert post(proxy, request_body(), path="/v1/embeddings")[0] == 404
    assert upstream.calls == []


def test_oversized_body_is_413(proxy, upstream):
    connection = http.client.HTTPConnection(*proxy.server_address[:2], timeout=10)
    connection.putrequest("POST", "/v1/chat/completions")
    connection.putheader("Authorization", f"Bearer {TOKEN}")
    connection.putheader("Content-Length", str(cbp.MAX_BODY_BYTES + 1))
    connection.endheaders()
    response = connection.getresponse()
    assert response.status == 413
    connection.close()
    assert upstream.calls == []


def test_keep_alive_serves_two_calls_on_one_connection(proxy, upstream):
    connection = http.client.HTTPConnection(*proxy.server_address[:2], timeout=10)
    for _ in range(2):
        connection.request("POST", "/v1/chat/completions", body=json.dumps(request_body()).encode(), headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"})
        response = connection.getresponse()
        assert response.status == 200
        response.read()
    connection.close()
    assert len(upstream.calls) == 2


def run_script(env: dict, *args: str) -> subprocess.CompletedProcess:
    base = {k: v for k, v in os.environ.items() if k not in (cbp.TOKEN_VARIABLE, *cbp.KEY_VARIABLES, cbp.UPSTREAM_VARIABLE)}
    return subprocess.run([sys.executable, str(SCRIPT), "--port", "0", *args], env={**base, **env}, capture_output=True, text=True, timeout=10, check=False)


@pytest.mark.parametrize(
    "env, needs",
    [
        ({"STUDIO_CHAT_ANTHROPIC_API_KEY": KEY}, "CLAUDE_BACKEND_PROXY_TOKEN"),
        ({"STUDIO_CHAT_ANTHROPIC_API_KEY": KEY, "CLAUDE_BACKEND_PROXY_TOKEN": "short"}, "CLAUDE_BACKEND_PROXY_TOKEN"),
        ({"CLAUDE_BACKEND_PROXY_TOKEN": TOKEN}, "ANTHROPIC_API_KEY"),
        ({"CLAUDE_BACKEND_PROXY_TOKEN": TOKEN, "ANTHROPIC_API_KEY": KEY, "CLAUDE_BACKEND_PROXY_UPSTREAM": "https://example.com/v1/chat/completions"}, "CLAUDE_BACKEND_PROXY_UPSTREAM"),
    ],
)
def test_refuses_to_start_without_token_key_or_with_a_remote_test_upstream(tmp_path, env, needs):
    done = run_script(env, "--log", str(tmp_path / "log.jsonl"))
    assert done.returncode == 2
    assert needs in done.stderr
    assert KEY not in done.stderr and TOKEN not in done.stderr


def test_bad_map_is_refused(tmp_path):
    done = run_script({"CLAUDE_BACKEND_PROXY_TOKEN": TOKEN, "ANTHROPIC_API_KEY": KEY}, "--map", "nonsense", "--log", str(tmp_path / "log.jsonl"))
    assert done.returncode == 2
    assert "NAME=ID" in done.stderr


def test_parse_map_keeps_the_default():
    assert cbp.parse_map(["a=b"]) == {"claude-opus-5.5": "claude-opus-5-5", "a": "b"}

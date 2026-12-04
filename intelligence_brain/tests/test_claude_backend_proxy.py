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
        self.location = None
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
                if fake.location:
                    self.send_header("Location", fake.location)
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
        # Already in the strict form Anthropic takes: the proxy leaves it as it is.
        "response_format": {"type": "json_schema", "json_schema": {"name": "items", "strict": True, "schema": {"type": "object", "additionalProperties": False}}},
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
    assert line["schema_adapted"] is False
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
    assert line["error"] == f"HTTP {status} rate_limit_error: slow down"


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


def step_format(strict=False):
    """The alignment step's response_format as the node sends it."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "step",
            "strict": strict,
            "schema": {"type": "object", "properties": {"action": {"type": "string", "enum": ["move", "ready"]}, "dx": {"type": "number"}}, "required": ["action"]},
        },
    }


def test_adapt_makes_the_step_schema_strict_and_keeps_required():
    body = request_body(response_format=step_format())
    assert cbp.adapt_response_format(body) is True
    spec = body["response_format"]["json_schema"]
    assert spec["strict"] is True
    assert spec["schema"] == {
        "type": "object",
        "properties": {"action": {"type": "string", "enum": ["move", "ready"]}, "dx": {"type": "number"}},
        "required": ["action"],
        "additionalProperties": False,
    }
    assert spec["name"] == "step"
    assert {k: v for k, v in body.items() if k != "response_format"} == {k: v for k, v in request_body().items() if k != "response_format"}


def test_adapt_closes_nested_objects_arrays_defs_and_combinators():
    schema = {
        "type": "object",
        "properties": {
            "items": {"type": "array", "items": {"type": "object", "properties": {"box": {"type": "object", "properties": {"x": {"type": "number"}}}}}},
            "pair": {"type": "array", "prefixItems": [{"type": "object", "properties": {}}, {"type": "string"}]},
            "either": {"anyOf": [{"type": "object", "properties": {"a": {"type": "string"}}}, {"type": "null"}]},
            "one": {"oneOf": [{"type": ["object", "null"], "properties": {"b": {"type": "string"}}}]},
            "all": {"allOf": [{"properties": {"c": {"type": "string"}}}]},
            "ref": {"$ref": "#/$defs/point"},
            "open": {"type": "object", "additionalProperties": True},
            "map": {"type": "object", "additionalProperties": {"type": "object", "properties": {"v": {"type": "number"}}}},
        },
        "$defs": {"point": {"type": "object", "properties": {"x": {"type": "number"}}, "required": ["x"]}},
        "definitions": {"old": {"type": "object", "properties": {}}},
        "required": ["items"],
    }
    body = {"model": "m", "response_format": {"type": "json_schema", "json_schema": {"name": "n", "schema": schema}}}
    assert cbp.adapt_response_format(body) is True
    s = body["response_format"]["json_schema"]["schema"]
    p = s["properties"]
    closed = [
        s,
        p["items"]["items"],
        p["items"]["items"]["properties"]["box"],
        p["pair"]["prefixItems"][0],
        p["either"]["anyOf"][0],
        p["one"]["oneOf"][0],
        p["all"]["allOf"][0],
        p["map"],
        p["map"]["additionalProperties"],
        s["$defs"]["point"],
        s["definitions"]["old"],
    ]
    for node in closed:
        assert node["additionalProperties"] is False or node is p["map"], node
    assert p["map"]["additionalProperties"]["additionalProperties"] is False
    # What a schema sets is kept, and no non-object schema gets the key.
    assert p["open"]["additionalProperties"] is True
    for node in (p["items"], p["pair"], p["pair"]["prefixItems"][1], p["either"], p["either"]["anyOf"][1], p["ref"], p["items"]["items"]["properties"]["box"]["properties"]["x"]):
        assert "additionalProperties" not in node, node
    # required lists are untouched.
    assert s["required"] == ["items"]
    assert s["$defs"]["point"]["required"] == ["x"]
    assert "required" not in p["items"]["items"]


def test_adapt_leaves_an_already_strict_schema_untouched():
    response_format = step_format(strict=True)
    response_format["json_schema"]["schema"]["additionalProperties"] = False
    body = request_body(response_format=response_format)
    before = json.dumps(body, sort_keys=True)
    assert cbp.adapt_response_format(body) is False
    assert json.dumps(body, sort_keys=True) == before


@pytest.mark.parametrize("response_format", [None, {"type": "json_object"}, {"type": "text"}, "json", {"type": "json_schema"}])
def test_adapt_leaves_other_formats_untouched(response_format):
    body = request_body()
    if response_format is None:
        del body["response_format"]
    else:
        body["response_format"] = response_format
    before = json.dumps(body, sort_keys=True)
    assert cbp.adapt_response_format(body) is False
    assert json.dumps(body, sort_keys=True) == before


def test_proxy_sends_the_adapted_schema_and_logs_it(proxy, upstream, log_path):
    assert post(proxy, request_body(response_format=step_format()))[0] == 200
    already = step_format(strict=True)
    already["json_schema"]["schema"]["additionalProperties"] = False
    assert post(proxy, request_body(response_format=already))[0] == 200
    sent = [call["body"] for call in upstream.calls]
    assert sent[0]["response_format"]["json_schema"]["strict"] is True
    assert sent[0]["response_format"]["json_schema"]["schema"]["additionalProperties"] is False
    assert sent[0]["response_format"]["json_schema"]["schema"]["required"] == ["action"]
    assert sent[1] == request_body(model="claude-opus-5-5", response_format=already)
    assert [line["schema_adapted"] for line in log_lines(log_path)] == [True, False]


def test_upstream_redirect_is_not_followed_and_is_502(log_path):
    first, second = FakeUpstream(), FakeUpstream()
    first.status, first.location, first.answer = 307, second.url, {"moved": True}
    server = start(first.url, log_path)
    try:
        status, _, raw = post(server, request_body())
        assert status == 502
        error = json.loads(raw)["error"]
        assert error["type"] == "upstream_redirect"
        assert error["message"] == cbp.REDIRECT_MESSAGE
        assert len(first.calls) == 1
        # The key never reached the host the redirect named.
        assert second.calls == []
        assert log_lines(log_path)[0]["status"] == 502
    finally:
        server.shutdown()
        server.server_close()
        first.close()
        second.close()


def test_environment_proxies_are_not_used(upstream, log_path, monkeypatch):
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    server = start(upstream.url, log_path)
    try:
        assert post(server, request_body())[0] == 200
        assert len(upstream.calls) == 1
    finally:
        server.shutdown()
        server.server_close()


class BrokenProxy(cbp.Proxy):
    def forward(self, body):
        raise ValueError(f"something broke near {KEY} and {PROMPT}")


def test_unexpected_exception_is_500_with_the_class_only_in_the_log(log_path):
    proxy = BrokenProxy(cbp.DEFAULT_MODELS, TOKEN, KEY, "http://127.0.0.1:9/v1/chat/completions", str(log_path))
    server = cbp.make_server(0, proxy)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    try:
        status, _, raw = post(server, request_body())
        assert status == 500
        assert json.loads(raw)["error"]["message"] == cbp.INTERNAL_MESSAGE
        [line] = log_lines(log_path)
        assert line["status"] == 500
        assert line["error"] == "internal error: ValueError"
        assert KEY not in log_path.read_text() and "secret-prompt-text" not in log_path.read_text()
    finally:
        server.shutdown()
        server.server_close()


def test_upstream_error_text_in_the_log_is_type_and_100_chars(proxy, upstream, log_path):
    upstream.status = 400
    upstream.answer = {"error": {"type": "invalid_request_error", "message": "x" * 150 + PROMPT}}
    assert post(proxy, request_body())[0] == 400
    [line] = log_lines(log_path)
    assert line["error"] == "HTTP 400 invalid_request_error: " + "x" * 100
    assert "secret-prompt-text" not in log_path.read_text()


def test_model_asked_is_truncated_in_the_log(proxy, log_path):
    assert post(proxy, request_body(model="m" * 500))[0] == 404
    assert log_lines(log_path)[0]["model_asked"] == "m" * 64


def raw_request(server, head: bytes) -> tuple[int, bytes]:
    with socket.create_connection(server.server_address[:2], timeout=10) as conn:
        conn.sendall(head)
        data = b""
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                break
            data += chunk
    status = int(data.split(b" ", 2)[1])
    return status, data


AUTH = f"Authorization: Bearer {TOKEN}\r\n".encode()


def test_transfer_encoding_is_refused(proxy, upstream):
    body = json.dumps(request_body()).encode()
    chunked = hex(len(body))[2:].encode() + b"\r\n" + body + b"\r\n0\r\n\r\n"
    status, _ = raw_request(proxy, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n" + AUTH + b"Transfer-Encoding: chunked\r\n\r\n" + chunked)
    assert status == 400
    assert upstream.calls == []


@pytest.mark.parametrize("value", [b"+12", b"-1", b"1e3", b"1 2", b"0x10", b"\xd9\xa1"])
def test_content_length_must_be_plain_digits(proxy, upstream, value):
    status, _ = raw_request(proxy, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n" + AUTH + b"Content-Length: " + value + b"\r\nConnection: close\r\n\r\n")
    assert status == 400
    assert upstream.calls == []


def test_missing_content_length_is_411(proxy, upstream):
    status, _ = raw_request(proxy, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n" + AUTH + b"Connection: close\r\n\r\n")
    assert status == 411


def test_request_line_control_characters_are_escaped_on_stderr(proxy, capfd):
    raw_request(proxy, b"GET /health\x1b[31m HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
    err = capfd.readouterr().err
    assert "\x1b" not in err
    assert "\\x1b" in err


def test_handler_waits_on_a_client_for_a_bounded_time():
    assert cbp.Handler.timeout == cbp.CLIENT_TIMEOUT_S
    assert cbp.UPSTREAM_TIMEOUT_S <= 120


@pytest.mark.parametrize("bad", ["sk ant key with spaces", "sk-ant-\u00e9t\u00e9-0123456789", "sk-ant-tab\tkey-0123456789"])
def test_refuses_a_key_that_cannot_stand_in_a_header(tmp_path, bad):
    done = run_script({"CLAUDE_BACKEND_PROXY_TOKEN": TOKEN, "ANTHROPIC_API_KEY": bad}, "--log", str(tmp_path / "log.jsonl"))
    assert done.returncode == 2
    assert "printable ASCII" in done.stderr
    assert bad not in done.stderr


def test_started_proxy_closes_inherited_descriptors_and_holds_no_flock(tmp_path, upstream):
    """A proxy started under `flock` must not keep the lock: the started
    process closes every inherited descriptor above 2."""
    import fcntl

    lock_path = tmp_path / "sim.lock"
    holder = open(lock_path, "w")  # noqa: SIM115
    fcntl.flock(holder, fcntl.LOCK_EX)
    env = {k: v for k, v in os.environ.items() if k not in (cbp.TOKEN_VARIABLE, *cbp.KEY_VARIABLES, cbp.UPSTREAM_VARIABLE)}
    env.update({"CLAUDE_BACKEND_PROXY_TOKEN": TOKEN, "ANTHROPIC_API_KEY": KEY, "CLAUDE_BACKEND_PROXY_UPSTREAM": upstream.url})
    child = subprocess.Popen(
        [sys.executable, str(SCRIPT), "--port", "0", "--log", str(tmp_path / "log.jsonl")],
        env=env, stderr=subprocess.PIPE, text=True, pass_fds=(holder.fileno(),),
    )
    try:
        line = child.stderr.readline()
        assert "listening on 127.0.0.1:" in line, line
        # The proxy runs; the test lets the lock go, as flock does when its command ends.
        holder.close()
        fds = sorted(int(fd) for fd in os.listdir(f"/proc/{child.pid}/fd"))
        assert all(fd <= 2 or os.readlink(f"/proc/{child.pid}/fd/{fd}").startswith("socket:") for fd in fds), fds
        with open(lock_path, "w") as again:
            fcntl.flock(again, fcntl.LOCK_EX | fcntl.LOCK_NB)  # raises if the proxy held it
    finally:
        child.terminate()
        child.wait(timeout=10)
        child.stderr.close()

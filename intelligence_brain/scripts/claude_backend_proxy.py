"""A loopback proxy that serves Claude models to a client of OpenAI's chat
completions API, such as the vlm_router_brain node's OpenAI-compatible
route (OPENAI_COMPATIBLE_API_BASE and OPENAI_COMPATIBLE_API_KEY).

The node asks for a model under its catalog name ("claude-opus-5.5");
Anthropic's OpenAI-compatible endpoint knows it under its API id
("claude-opus-5-5"). The proxy renames the model and forwards the call
with the Anthropic key, so the node never holds that key: it holds a proxy
token instead.

The one other change is to a `response_format` of type json_schema, which
Anthropic's endpoint takes only in strict form (`adapt_response_format`):
the proxy sets `strict` to true and gives every object schema that does
not set it `additionalProperties: false`. It changes nothing else: the
`required` lists stay as they are, so an optional property stays optional.

    export CLAUDE_BACKEND_PROXY_TOKEN=...      # the token clients send
    export STUDIO_CHAT_ANTHROPIC_API_KEY=...   # or ANTHROPIC_API_KEY
    python3 claude_backend_proxy.py [--port 8912] [--map NAME=ID ...] [--log FILE]

Python standard library only. It listens on 127.0.0.1 and nowhere else.

POST /v1/chat/completions (or /chat/completions) needs
"Authorization: Bearer <token>"; any other token gets 401. A model outside
the map gets 404 naming it: a model that is not Claude (a Gemini name, say)
fails visibly and is never served by another. A streaming call gets 400.
The upstream status, body and content type come back unchanged; an
upstream that cannot be reached, or that answers with a redirect (never
followed: it would carry the key to another host), gives 502, one that
does not answer in time 504. Environment proxies (*_proxy) are not used. GET /health needs no token and gives {"ok": true, "models": map}.

At its start the proxy closes every inherited descriptor above 2, so it
never holds a lock (such as `flock`'s) of the process that started it.

Each call adds one JSON line to the log: ts, model_asked, model_sent,
schema_adapted, status, latency_s, usage (prompt_tokens, completion_tokens)
and a short error. Never the key, the token, the images or the prompt.
"""

from __future__ import annotations

import argparse
import hmac
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

HOST = "127.0.0.1"
DEFAULT_PORT = 8912
ANTHROPIC_CHAT_COMPLETIONS = "https://api.anthropic.com/v1/chat/completions"
DEFAULT_MODELS = {"claude-opus-5.5": "claude-opus-5-5"}
DEFAULT_LOG = os.path.expanduser("~/workspace/peppy/intelligence-workspace/logs/claude_backend_proxy.jsonl")
TOKEN_VARIABLE = "CLAUDE_BACKEND_PROXY_TOKEN"
KEY_VARIABLES = ("STUDIO_CHAT_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY")
# Tests only: an upstream on loopback in place of Anthropic's endpoint.
UPSTREAM_VARIABLE = "CLAUDE_BACKEND_PROXY_UPSTREAM"
CHAT_PATHS = ("/v1/chat/completions", "/chat/completions")
MAX_BODY_BYTES = 20 * 1024 * 1024
UPSTREAM_TIMEOUT_S = 65.0
# How long the proxy waits on a client's socket.
CLIENT_TIMEOUT_S = 300.0
MIN_TOKEN_LENGTH = 16
ERROR_TEXT_LIMIT = 200
UPSTREAM_MESSAGE_LIMIT = 100
MODEL_LOG_LIMIT = 64
CONTENT_LENGTH = re.compile(r"[0-9]{1,12}")
REDIRECT_MESSAGE = "the upstream answered with a redirect, which this proxy does not follow"
INTERNAL_MESSAGE = "internal error of claude_backend_proxy"


class UpstreamRedirect(Exception):
    """The upstream answered with a 3xx."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Follows no redirect: the 3xx comes back as an HTTPError."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# No redirect is followed and no proxy of the environment is used: the
# request, and the key in it, go to the upstream and nowhere else.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def is_header_safe(value: str) -> bool:
    """Printable ASCII without spaces: a value that can stand in a header."""
    return bool(value) and all(33 <= ord(c) <= 126 for c in value)


def error_body(message: str, kind: str, code: str | None = None) -> bytes:
    """An error in the form of OpenAI's API."""
    return json.dumps({"error": {"message": message, "type": kind, "param": None, "code": code}}).encode()


class Proxy:
    """What the handler needs: the model map, the secrets, the upstream
    and the log."""

    def __init__(self, models: Mapping[str, str], token: str, key: str, upstream: str, log_path: str, timeout_s: float = UPSTREAM_TIMEOUT_S) -> None:
        self.models = dict(models)
        self._token = token.encode()
        self._key = key
        self._secrets = (token, key)
        self.upstream = upstream
        self.log_path = log_path
        self.timeout_s = timeout_s
        self._log_lock = threading.Lock()

    def authorized(self, header: str | None) -> bool:
        if not header or not header.startswith("Bearer "):
            return False
        return hmac.compare_digest(header[len("Bearer "):].strip().encode(), self._token)

    def forward(self, body: bytes) -> tuple[int, str, bytes]:
        """The upstream's answer to `body`: status, content type, body."""
        request = urllib.request.Request(
            self.upstream,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {self._key}",
                "User-Agent": "claude-backend-proxy/1",
            },
        )
        try:
            with _OPENER.open(request, timeout=self.timeout_s) as response:
                status, content_type, answer = response.status, response.headers.get("Content-Type", "application/json"), response.read()
        except urllib.error.HTTPError as error:
            status, content_type, answer = error.code, error.headers.get("Content-Type", "application/json"), error.read()
        if 300 <= status < 400:
            raise UpstreamRedirect(status)
        return status, content_type, answer

    def scrub(self, text: str) -> str:
        """`text`, short, with neither secret in it."""
        for secret in self._secrets:
            if secret:
                text = text.replace(secret, "[redacted]")
        return text[:ERROR_TEXT_LIMIT]

    def log(self, record: dict) -> None:
        line = json.dumps(record, separators=(",", ":"))
        with self._log_lock:
            try:
                with open(self.log_path, "a") as handle:
                    handle.write(line + "\n")
            except OSError as error:
                print(f"claude_backend_proxy: cannot write the log: {error}", file=sys.stderr)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "claude-backend-proxy/1"
    sys_version = ""
    # The socket timeout on a client's connection.
    timeout = CLIENT_TIMEOUT_S

    @property
    def proxy(self) -> Proxy:
        return self.server.proxy  # type: ignore[attr-defined]

    def log_message(self, format: str, *args) -> None:
        # The JSON log says what each call did; the request line is enough
        # here, with its control characters escaped as the base class does.
        message = format % args
        table = getattr(self, "_control_char_table", None)
        if table is not None:
            message = message.translate(table)
        sys.stderr.write(f"{self.log_date_time_string()} {message}\n")

    def _send(self, status: int, body: bytes, content_type: str = "application/json", close: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if urlsplit(self.path).path == "/health":
            self._send(200, json.dumps({"ok": True, "models": self.proxy.models}).encode())
        else:
            self._send(404, error_body(f"no such path: {urlsplit(self.path).path}", "invalid_request_error", "not_found"))

    def do_POST(self) -> None:
        started = time.monotonic()
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model_asked": None, "model_sent": None, "schema_adapted": False, "status": None, "latency_s": None, "usage": None, "error": None}
        try:
            status, body, content_type, close = self._chat(record)
        except Exception as error:  # noqa: BLE001
            # Whatever went wrong, the client gets a fixed message and the
            # log the class of the exception only.
            record["error"] = f"internal error: {type(error).__name__}"
            status, body, content_type, close = 500, error_body(INTERNAL_MESSAGE, "internal_error"), "application/json", True
        record["status"] = status
        record["latency_s"] = round(time.monotonic() - started, 3)
        # The line is in the log before the client has the answer.
        self.proxy.log(record)
        self._send(status, body, content_type, close)

    def _refusal(self, record: dict, status: int, message: str, kind: str, code: str | None, close: bool = False) -> tuple[int, bytes, str, bool]:
        record["error"] = self.proxy.scrub(message)
        return status, error_body(message, kind, code), "application/json", close

    def _chat(self, record: dict) -> tuple[int, bytes, str, bool]:
        """The answer to the call: status, body, content type and whether
        the connection closes after it."""
        path = urlsplit(self.path).path
        # A refusal before the body is read closes the connection, so the
        # unread body is never taken for the next request.
        if path not in CHAT_PATHS:
            return self._refusal(record, 404, f"no such path: {path}", "invalid_request_error", "not_found", close=True)
        if not self.proxy.authorized(self.headers.get("Authorization")):
            return self._refusal(record, 401, "missing or wrong proxy token", "authentication_error", "invalid_api_key", close=True)
        if self.headers.get("Transfer-Encoding") is not None:
            return self._refusal(record, 400, "Transfer-Encoding is not supported: send Content-Length", "invalid_request_error", None, close=True)
        lengths = self.headers.get_all("Content-Length") or []
        if not lengths:
            return self._refusal(record, 411, "Content-Length is required", "invalid_request_error", None, close=True)
        if len(lengths) != 1 or not CONTENT_LENGTH.fullmatch(lengths[0].strip()):
            return self._refusal(record, 400, "Content-Length must be one number", "invalid_request_error", None, close=True)
        length = int(lengths[0].strip())
        if length > MAX_BODY_BYTES:
            return self._refusal(record, 413, f"the body is over {MAX_BODY_BYTES} bytes", "invalid_request_error", None, close=True)
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            return self._refusal(record, 400, "the body is not JSON", "invalid_request_error", None)
        if not isinstance(body, dict):
            return self._refusal(record, 400, "the body is not a JSON object", "invalid_request_error", None)
        asked = body.get("model")
        record["model_asked"] = asked[:MODEL_LOG_LIMIT] if isinstance(asked, str) else None
        if not isinstance(asked, str) or asked not in self.proxy.models:
            served = ", ".join(sorted(self.proxy.models))
            return self._refusal(record, 404, f"The model `{str(asked)[:100]}` is not served by this proxy (claude_backend_proxy serves: {served})", "invalid_request_error", "model_not_found")
        if body.get("stream"):
            return self._refusal(record, 400, "streaming is not supported by this proxy: send stream false", "invalid_request_error", None)
        body["model"] = record["model_sent"] = self.proxy.models[asked]
        record["schema_adapted"] = adapt_response_format(body)
        try:
            status, content_type, answer = self.proxy.forward(json.dumps(body).encode())
        except UpstreamRedirect:
            return self._refusal(record, 502, REDIRECT_MESSAGE, "upstream_redirect", None)
        except TimeoutError:
            return self._refusal(record, 504, f"the upstream did not answer in {self.proxy.timeout_s:g} s", "upstream_timeout", None)
        except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
            reason = getattr(error, "reason", error)
            if isinstance(reason, TimeoutError):
                return self._refusal(record, 504, f"the upstream did not answer in {self.proxy.timeout_s:g} s", "upstream_timeout", None)
            return self._refusal(record, 502, f"cannot reach the upstream: {type(reason).__name__}: {reason}", "upstream_unreachable", None)
        record["usage"], record["error"] = self._summary(status, answer)
        return status, answer, content_type, False

    def _summary(self, status: int, answer: bytes) -> tuple[dict | None, str | None]:
        """The usage and the short error the upstream's answer gives."""
        try:
            parsed = json.loads(answer)
        except (ValueError, UnicodeDecodeError):
            return None, (None if status < 400 else self.proxy.scrub(f"HTTP {status}, body not JSON"))
        if not isinstance(parsed, dict):
            return None, None
        usage = parsed.get("usage")
        tokens = None
        if isinstance(usage, dict):
            tokens = {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens") if isinstance(usage.get(k), int)} or None
        error = None
        if status >= 400:
            # The error's type and the start of its message only: an
            # upstream message may quote the request.
            detail = parsed.get("error")
            kind = detail.get("type") if isinstance(detail, dict) else None
            message = detail.get("message") if isinstance(detail, dict) else detail
            error = self.proxy.scrub(f"HTTP {status} {kind}: {str(message)[:UPSTREAM_MESSAGE_LIMIT]}")
        return tokens, error


# The keys under which a schema holds other schemas: a schema each, a list
# of schemas, or a map of names to schemas.
_SUBSCHEMA = ("items", "additionalItems", "contains", "not", "if", "then", "else")
_SUBSCHEMA_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems", "items")
_SUBSCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions")


def adapt_response_format(body: dict) -> bool:
    """Make a json_schema `response_format` of `body` strict, in place, as
    Anthropic's OpenAI-compatible endpoint wants it: `strict` true, and
    `additionalProperties: false` on each object schema that does not set
    it. True when anything changed. Any other response_format, and the
    rest of the schema (its `required` lists among it), stay as they are."""
    response_format = body.get("response_format")
    if not isinstance(response_format, dict) or response_format.get("type") != "json_schema":
        return False
    spec = response_format.get("json_schema")
    if not isinstance(spec, dict):
        return False
    changed = False
    if spec.get("strict") is not True:
        spec["strict"] = True
        changed = True
    if isinstance(spec.get("schema"), dict):
        changed = _close_objects(spec["schema"]) or changed
    return changed


def _is_object_schema(schema: dict) -> bool:
    kind = schema.get("type")
    if kind == "object" or (isinstance(kind, list) and "object" in kind):
        return True
    return kind is None and "properties" in schema


def _close_objects(schema: dict) -> bool:
    changed = False
    if _is_object_schema(schema) and "additionalProperties" not in schema:
        schema["additionalProperties"] = False
        changed = True
    for key in _SUBSCHEMA:
        if isinstance(schema.get(key), dict):
            changed = _close_objects(schema[key]) or changed
    for key in _SUBSCHEMA_LISTS:
        if isinstance(schema.get(key), list):
            for sub in schema[key]:
                if isinstance(sub, dict):
                    changed = _close_objects(sub) or changed
    for key in _SUBSCHEMA_MAPS:
        if isinstance(schema.get(key), dict):
            for sub in schema[key].values():
                if isinstance(sub, dict):
                    changed = _close_objects(sub) or changed
    # A schema for the extra properties of an object is a schema too.
    if isinstance(schema.get("additionalProperties"), dict):
        changed = _close_objects(schema["additionalProperties"]) or changed
    return changed


def make_server(port: int, proxy: Proxy) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((HOST, port), Handler)
    server.daemon_threads = True
    server.proxy = proxy  # type: ignore[attr-defined]
    return server


def parse_map(pairs: list[str]) -> dict[str, str]:
    models = dict(DEFAULT_MODELS)
    for pair in pairs:
        name, sep, model_id = pair.partition("=")
        if not sep or not name.strip() or not model_id.strip():
            raise ValueError(f"--map takes NAME=ID, not {pair!r}")
        models[name.strip()] = model_id.strip()
    return models


def loopback_upstream(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost")


def main(argv: list[str] | None = None, environ: Mapping[str, str] = os.environ) -> int:
    parser = argparse.ArgumentParser(description="Serve Claude models to an OpenAI chat completions client, on 127.0.0.1.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"the port on 127.0.0.1 (default {DEFAULT_PORT})")
    parser.add_argument("--map", action="append", default=[], metavar="NAME=ID", help="serve model NAME as Anthropic model ID (repeatable)")
    parser.add_argument("--log", default=DEFAULT_LOG, help="the JSON lines log of the calls")
    args = parser.parse_args(argv)

    try:
        models = parse_map(args.map)
    except ValueError as error:
        print(f"claude_backend_proxy: {error}", file=sys.stderr)
        return 2
    token = environ.get(TOKEN_VARIABLE, "").strip()
    if len(token) < MIN_TOKEN_LENGTH:
        print(f"claude_backend_proxy: set {TOKEN_VARIABLE} to a token of at least {MIN_TOKEN_LENGTH} characters", file=sys.stderr)
        return 2
    if not is_header_safe(token):
        print(f"claude_backend_proxy: {TOKEN_VARIABLE} must be printable ASCII without spaces", file=sys.stderr)
        return 2
    key = next((environ[v].strip() for v in KEY_VARIABLES if environ.get(v, "").strip()), "")
    if not key:
        print(f"claude_backend_proxy: set {' or '.join(KEY_VARIABLES)} to the Anthropic API key", file=sys.stderr)
        return 2
    if not is_header_safe(key):
        print(f"claude_backend_proxy: the Anthropic key ({' or '.join(KEY_VARIABLES)}) must be printable ASCII without spaces", file=sys.stderr)
        return 2
    upstream = environ.get(UPSTREAM_VARIABLE, "").strip() or ANTHROPIC_CHAT_COMPLETIONS
    if upstream != ANTHROPIC_CHAT_COMPLETIONS and not loopback_upstream(upstream):
        # The key goes to the upstream: only Anthropic, or a test's fake on loopback.
        print(f"claude_backend_proxy: {UPSTREAM_VARIABLE} must be an http:// address on 127.0.0.1 or localhost", file=sys.stderr)
        return 2
    log_dir = os.path.dirname(os.path.abspath(args.log))
    os.makedirs(log_dir, exist_ok=True)

    try:
        server = make_server(args.port, Proxy(models, token, key, upstream, args.log))
    except OSError as error:
        print(f"claude_backend_proxy: cannot listen on {HOST}:{args.port}: {error}", file=sys.stderr)
        return 1
    host, port = server.server_address[:2]
    print(f"claude_backend_proxy: listening on {host}:{port}, models {json.dumps(models)}, log {args.log}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def close_inherited_descriptors() -> None:
    """Close every descriptor above 2 the proxy inherited, such as the one
    `flock` holds its lock on, so the long-lived proxy never keeps a lock
    of the process that started it."""
    try:
        limit = os.sysconf("SC_OPEN_MAX")
    except (ValueError, OSError):
        limit = 65536
    os.closerange(3, limit if limit > 0 else 65536)


if __name__ == "__main__":
    close_inherited_descriptors()
    sys.exit(main())

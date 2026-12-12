"""The worker pipe: one JSON object per line, in both directions.

Values travel as JSON with four tagged forms that plain JSON lacks:

- a numpy array is `{"__ndarray__": <base64 of the .npy bytes>}`; the decoder
  loads it with `allow_pickle=False`, so an array never carries code;
- a `bytes` value is `{"__bytes__": <base64>}`;
- a `brainlib.frame.Frame` is `{"__frame__": <Frame.to_wire()>}`;
- a `brainlib.frame.Intrinsics` is `{"__intrinsics__": <Intrinsics.to_wire()>}`.

A tagged form is a dict with exactly that one key. Tuples travel as lists and
numpy scalars as the Python number they hold. NaN and the infinities travel
as the `NaN`, `Infinity` and `-Infinity` tokens of Python's `json` module, which
both ends of the pipe use.

One message, its newline included, is at most `MAX_MESSAGE_BYTES`. Encoding a
larger one raises `MessageTooLarge` before anything is written, and reading a
line longer than the bound raises it too.

Messages (README, "The worker pipe"):

- host to worker: `cell`, `reply`;
- worker to host: `ready` (once, when the worker's namespace is set up),
  `request`, `cell_result`.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import math
from typing import Any, BinaryIO

import numpy as np

from brainlib.frame import Frame, Intrinsics

MAX_MESSAGE_BYTES = 64 * 1024 * 1024

CELL = "cell"
REPLY = "reply"
READY = "ready"
REQUEST = "request"
CELL_RESULT = "cell_result"

HOST_TO_WORKER = (CELL, REPLY)
WORKER_TO_HOST = (READY, REQUEST, CELL_RESULT)

_NDARRAY = "__ndarray__"
_BYTES = "__bytes__"
_FRAME = "__frame__"
_INTRINSICS = "__intrinsics__"


class ProtocolError(Exception):
    """A message that does not follow the worker pipe's rules."""


class MessageTooLarge(ProtocolError):
    """A message longer than `MAX_MESSAGE_BYTES`."""


# Values


def encode_value(value: Any) -> Any:
    """`value` as plain JSON values, with the tagged forms of the module docstring."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, np.ndarray):
        return {_NDARRAY: _array_to_base64(value)}
    if isinstance(value, np.generic):
        return value.item() if not isinstance(value, np.void) else encode_value(np.asarray(value))
    if isinstance(value, Frame):
        return {_FRAME: encode_value(value.to_wire())}
    if isinstance(value, Intrinsics):
        return {_INTRINSICS: value.to_wire()}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {_BYTES: base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if isinstance(key, (bool, int, float, np.integer)) and not isinstance(key, str):
                key = str(key.item() if isinstance(key, np.generic) else key)
            elif not isinstance(key, str):
                raise ProtocolError(f"a dict key must be a string or a number, not {type(key).__name__}")
            out[key] = encode_value(item)
        return out
    if isinstance(value, (list, tuple, set, frozenset)):
        return [encode_value(item) for item in value]
    raise ProtocolError(f"a value of type {type(value).__name__} cannot travel over the worker pipe")


def decode_value(value: Any) -> Any:
    """The inverse of `encode_value` (tuples and sets come back as lists)."""
    if isinstance(value, list):
        return [decode_value(item) for item in value]
    if isinstance(value, dict):
        if len(value) == 1:
            (key, item), = value.items()
            if key == _NDARRAY:
                return _array_from_base64(item)
            if key == _BYTES:
                return _b64decode(item, "bytes")
            if key == _FRAME:
                return _from_wire(Frame, decode_value(item), "frame")
            if key == _INTRINSICS:
                return _from_wire(Intrinsics, item, "intrinsics")
        return {key: decode_value(item) for key, item in value.items()}
    return value


def _from_wire(kind: type, payload: Any, what: str) -> Any:
    """`kind.from_wire(payload)`, with a payload that lacks a field or holds
    one of the wrong type refused as a `ProtocolError`, as any other
    malformed message is."""
    try:
        return kind.from_wire(payload)
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as error:
        raise ProtocolError(f"malformed {what} payload: {error!r}") from error


def _array_to_base64(array: np.ndarray) -> str:
    if array.dtype.hasobject:
        raise ProtocolError(
            "a numpy array of dtype object cannot travel over the worker pipe; "
            "convert it to a numeric dtype or to a list"
        )
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return binascii.b2a_base64(buffer.getbuffer(), newline=False).decode("ascii")


def _array_from_base64(text: Any) -> np.ndarray:
    raw = _b64decode(text, "ndarray")
    try:
        return np.load(io.BytesIO(raw), allow_pickle=False)
    except Exception as error:  # a malformed .npy payload
        raise ProtocolError(f"malformed ndarray payload: {error}") from error


def _b64decode(text: Any, what: str) -> bytes:
    if not isinstance(text, str):
        raise ProtocolError(f"a {what} payload must be a base64 string")
    try:
        return binascii.a2b_base64(text, strict_mode=True)
    except (binascii.Error, ValueError) as error:
        raise ProtocolError(f"malformed base64 in a {what} payload: {error}") from error


# Framing


def dumps(message: dict) -> bytes:
    """One message as one line of UTF-8 JSON with its newline.

    The message's values are encoded with `encode_value`. Raises
    `MessageTooLarge` when the line would exceed `MAX_MESSAGE_BYTES` and
    `ProtocolError` for a value that cannot travel.
    """
    validate(message)
    text = json.dumps(encode_value(message), ensure_ascii=True, separators=(",", ":"))
    line = text.encode("ascii") + b"\n"
    if len(line) > MAX_MESSAGE_BYTES:
        raise MessageTooLarge(
            f"a {message.get('type')} message of {len(line)} bytes exceeds the worker pipe's bound "
            f"of {MAX_MESSAGE_BYTES} bytes; send smaller arrays (crop or downscale images)"
        )
    return line


def loads(line: bytes) -> dict:
    """One line (with or without its newline) as a decoded, validated message."""
    if len(line) > MAX_MESSAGE_BYTES:
        raise MessageTooLarge(f"a line of {len(line)} bytes exceeds the bound of {MAX_MESSAGE_BYTES} bytes")
    try:
        raw = json.loads(line)
    except ValueError as error:  # JSONDecodeError, UnicodeDecodeError, an integer over the digit limit
        raise ProtocolError(f"a line that is not JSON: {error}") from error
    except RecursionError as error:
        raise ProtocolError("a line nested too deeply") from error
    if not isinstance(raw, dict):
        raise ProtocolError("a message must be a JSON object")
    try:
        message = decode_value(raw)
    except RecursionError as error:
        raise ProtocolError("a message nested too deeply") from error
    validate(message)
    return message


def write_message(stream: BinaryIO, message: dict) -> None:
    """Write one message to a binary stream and flush it."""
    stream.write(dumps(message))
    stream.flush()


def read_message(stream: BinaryIO) -> dict | None:
    """Read one message from a binary stream; None at the end of the stream."""
    line = stream.readline(MAX_MESSAGE_BYTES + 1)
    if not line:
        return None
    if not line.endswith(b"\n"):
        if len(line) > MAX_MESSAGE_BYTES:
            raise MessageTooLarge(f"a line longer than the bound of {MAX_MESSAGE_BYTES} bytes")
        raise ProtocolError("the stream ended in the middle of a message")
    return loads(line)


# Messages


def cell(cell_id: int, code: str) -> dict:
    return {"type": CELL, "id": cell_id, "code": code}


def reply_result(request_id: int, result: Any) -> dict:
    return {"type": REPLY, "id": request_id, "result": result}


def reply_error(
    request_id: int,
    *,
    kind: str,
    operation: str,
    outcome: str,
    failure_kind: str,
    message: str,
) -> dict:
    """A failed reply. `kind` is "robot" for a `RobotError` of the handler,
    "internal" for an unexpected failure of the host, "protocol" for a
    request the host could not read."""
    return {
        "type": REPLY,
        "id": request_id,
        "error": {
            "kind": kind,
            "operation": operation,
            "outcome": outcome,
            "failure_kind": failure_kind,
            "message": message,
        },
    }


def ready(pid: int, python: str, namespace: list[str], import_errors: dict[str, str]) -> dict:
    return {
        "type": READY,
        "pid": pid,
        "python": python,
        "namespace": namespace,
        "import_errors": import_errors,
    }


def request(request_id: int, op: str, args: dict) -> dict:
    return {"type": REQUEST, "id": request_id, "op": op, "args": args}


def cell_result(
    cell_id: int,
    *,
    ok: bool,
    stdout: str,
    stderr: str,
    error: dict | None,
    value: str | None,
    duration_s: float,
) -> dict:
    return {
        "type": CELL_RESULT,
        "id": cell_id,
        "ok": ok,
        "stdout": stdout,
        "stderr": stderr,
        "error": error,
        "value": value,
        "duration_s": duration_s,
    }


_REQUIRED: dict[str, dict[str, tuple[type, ...]]] = {
    CELL: {"id": (int,), "code": (str,)},
    REPLY: {"id": (int,)},
    READY: {"pid": (int,)},
    REQUEST: {"id": (int,), "op": (str,), "args": (dict,)},
    CELL_RESULT: {
        "id": (int,),
        "ok": (bool,),
        "stdout": (str,),
        "stderr": (str,),
        "value": (str, type(None)),
        "duration_s": (int, float),
    },
}


def validate(message: Any) -> None:
    """Raise `ProtocolError` unless `message` is one of the pipe's messages."""
    if not isinstance(message, dict):
        raise ProtocolError("a message must be a dict")
    kind = message.get("type")
    fields = _REQUIRED.get(kind) if isinstance(kind, str) else None
    if fields is None:
        raise ProtocolError(f"unknown message type {kind!r}")
    for name, types in fields.items():
        if name not in message:
            raise ProtocolError(f"a {kind} message lacks {name!r}")
        value = message[name]
        if not isinstance(value, types) or (isinstance(value, bool) and bool not in types):
            raise ProtocolError(f"the {name!r} of a {kind} message has type {type(value).__name__}")
    if kind == REPLY:
        has_result = "result" in message
        has_error = "error" in message
        if has_result == has_error:
            raise ProtocolError("a reply holds exactly one of 'result' and 'error'")
        if has_error:
            error = message["error"]
            if not isinstance(error, dict) or not all(
                isinstance(error.get(key), str) for key in ("kind", "operation", "outcome", "failure_kind", "message")
            ):
                raise ProtocolError("a reply error needs the strings kind, operation, outcome, failure_kind, message")
    if kind == CELL_RESULT:
        error = message.get("error")
        if error is not None and not (
            isinstance(error, dict) and all(isinstance(error.get(key), str) for key in ("type", "message", "traceback"))
        ):
            raise ProtocolError("a cell_result error needs the strings type, message, traceback")
        try:
            finite = math.isfinite(float(message["duration_s"]))
        except OverflowError:  # an int too large for a float
            finite = False
        if not finite:
            raise ProtocolError("a cell_result duration_s must be finite")

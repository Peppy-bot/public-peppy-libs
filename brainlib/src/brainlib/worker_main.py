"""The worker's entry point: `python3 -m brainlib.worker_main`.

It runs inside the worker container with the pipe to the trusted host on its
stdin and stdout. At start it moves the pipe to private file descriptors and
points fd 0 at /dev/null and fd 1 at stderr, so that nothing a cell prints,
not even a subprocess or a C library writing to fd 1, reaches the pipe. Its
stderr is the host's worker log.

It keeps one namespace across cells, set up by `brainlib.api.cell_namespace()`,
and sends `ready` once that namespace exists. Then, for each `cell` message, it
runs the cell like a notebook cell: the statements run in order and, when the
last statement is an expression, its value is the cell's value (its repr,
bounded, also bound to `_`). While a cell runs, each API call is a `request` on
the pipe and blocks until the host's `reply`. The cell's print, sys.stdout and
sys.stderr go to per-cell buffers that keep the head and the tail of a long
output. The worker answers each cell with one `cell_result`.
"""

from __future__ import annotations

import ast
import io
import linecache
import os
import sys
import time
import traceback

from brainlib import api, protocol
from brainlib.errors import RobotError

# Bounds of what one cell_result carries.
STREAM_LIMIT_CHARS = 20_000
VALUE_LIMIT_CHARS = 4_000
MESSAGE_LIMIT_CHARS = 4_000
TRACEBACK_LIMIT_CHARS = 8_000


class BoundedText(io.TextIOBase):
    """A text stream that keeps the first and the last `limit / 2` characters
    written to it and counts the rest."""

    def __init__(self, limit: int = STREAM_LIMIT_CHARS):
        super().__init__()
        self._head_limit = limit // 2
        self._tail_limit = limit - self._head_limit
        self._head: list[str] = []
        self._head_size = 0
        self._tail = ""
        self._total = 0

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        written = len(text)
        self._total += written
        room = self._head_limit - self._head_size
        if room > 0:
            self._head.append(text[:room])
            self._head_size += min(room, len(text))
            text = text[room:]
        if text:
            self._tail += text
            if len(self._tail) > 2 * self._tail_limit:
                self._tail = self._tail[-self._tail_limit :]
        return written

    def getvalue(self) -> str:
        head = "".join(self._head)
        tail = self._tail[-self._tail_limit :] if self._tail else ""
        omitted = self._total - len(head) - len(tail)
        if omitted > 0:
            return f"{head}\n... [{omitted} characters omitted] ...\n{tail}"
        return head + tail


def _bounded(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [{len(text) - 2 * half} characters omitted] ...\n{text[-half:]}"


def _is_cell_file(filename: str) -> bool:
    return filename.startswith("<cell ")


def describe_error(error: BaseException) -> dict:
    """The `error` of a cell_result: type, message and a traceback of the
    cell's own frames (plus the innermost frame when the error was raised
    outside the cell). A RobotError also carries its fields as `robot_error`."""
    if isinstance(error, SyntaxError) and _is_cell_file(error.filename or ""):
        text = "".join(traceback.format_exception_only(type(error), error))
    else:
        frames = traceback.extract_tb(error.__traceback__)
        kept = [frame for frame in frames if _is_cell_file(frame.filename)]
        if frames and not _is_cell_file(frames[-1].filename):
            kept.append(frames[-1])
        text = "Traceback (most recent call last):\n" + "".join(traceback.format_list(kept))
        text += "".join(traceback.format_exception_only(type(error), error))
    described = {
        "type": type(error).__name__,
        "message": _bounded(str(error), MESSAGE_LIMIT_CHARS),
        "traceback": _bounded(text, TRACEBACK_LIMIT_CHARS),
    }
    if isinstance(error, RobotError):
        described["robot_error"] = error.to_wire()
    return described


def run_cell(namespace: dict, cell_id: int, code: str) -> dict:
    """Run one cell in `namespace` and return its cell_result message."""
    filename = f"<cell {cell_id}>"
    linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
    stdout = BoundedText()
    stderr = BoundedText()
    saved = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = stdout, stderr
    value: str | None = None
    error: dict | None = None
    start = time.perf_counter()
    try:
        tree = ast.parse(code, filename, "exec")
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        exec(compile(tree, filename, "exec"), namespace)
        if last is not None:
            result = eval(compile(last, filename, "eval"), namespace)
            if result is not None:
                namespace["_"] = result
                value = _repr(result)
    except BaseException as caught:  # the cell's failure, SystemExit included
        error = describe_error(caught)
    finally:
        duration_s = time.perf_counter() - start
        sys.stdout, sys.stderr = saved
    return protocol.cell_result(
        cell_id,
        ok=error is None,
        stdout=stdout.getvalue(),
        stderr=stderr.getvalue(),
        error=error,
        value=value,
        duration_s=duration_s,
    )


def _repr(value) -> str:
    try:
        text = repr(value)
    except Exception as error:
        text = f"<repr failed: {type(error).__name__}: {error}>"
    return _bounded(text, VALUE_LIMIT_CHARS)


def main() -> int:
    pipe_in = os.fdopen(os.dup(0), "rb")
    pipe_out = os.fdopen(os.dup(1), "wb")
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)
    os.dup2(2, 1)
    sys.stdin = open(os.devnull, "r")
    sys.stdout = sys.stderr
    try:
        os.chdir("/tmp")
    except OSError:
        pass

    transport = api.PipeTransport(pipe_in, pipe_out)
    api.set_transport(transport)
    import_errors: dict[str, str] = {}
    namespace = api.cell_namespace(import_errors)
    for name, text in import_errors.items():
        print(f"brainlib.worker_main: brainlib.{name} is not in the namespace: {text}", file=sys.stderr)
    protocol.write_message(
        pipe_out,
        protocol.ready(
            os.getpid(),
            sys.version.split()[0],
            sorted(name for name in namespace if not name.startswith("__")),
            import_errors,
        ),
    )

    while True:
        try:
            message = protocol.read_message(pipe_in)
        except protocol.ProtocolError as error:
            print(f"brainlib.worker_main: {error}", file=sys.stderr)
            return 2
        if message is None:
            return 0
        if message["type"] == protocol.CELL:
            transport.set_cell_runs(True)
            try:
                result = run_cell(namespace, message["id"], message["code"])
            finally:
                # Waits for a call in flight from a thread of the cell, so
                # its reply is read before the next host message is.
                transport.set_cell_runs(False)
            protocol.write_message(pipe_out, result)
        else:
            print(
                f"brainlib.worker_main: ignored a {message['type']} message (id {message.get('id')}) between cells",
                file=sys.stderr,
            )


if __name__ == "__main__":
    sys.exit(main())

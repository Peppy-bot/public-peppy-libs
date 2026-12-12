"""The worker pipe's framing and value codec."""

import io
import json
import math

import numpy as np
import pytest

from brainlib import protocol
from brainlib.frame import Frame, Intrinsics


def round_trip(value):
    line = protocol.dumps(protocol.reply_result(1, value))
    assert line.endswith(b"\n") and line.count(b"\n") == 1
    return protocol.loads(line)["result"]


@pytest.mark.parametrize(
    "array",
    [
        np.arange(24, dtype=np.uint8).reshape(2, 4, 3),
        np.linspace(-1, 1, 12, dtype=np.float32).reshape(3, 4),
        np.array([[1.5, np.nan], [np.inf, -np.inf]], dtype=np.float64),
        np.zeros((0, 3), dtype=np.float64),
        np.array(7, dtype=np.int64),
        np.array([True, False]),
        np.asfortranarray(np.arange(6, dtype=np.int16).reshape(2, 3)),
    ],
)
def test_arrays_round_trip_exactly(array):
    decoded = round_trip(array)
    assert isinstance(decoded, np.ndarray)
    assert decoded.dtype == array.dtype
    assert decoded.shape == array.shape
    np.testing.assert_array_equal(decoded, array)


def test_nested_values_round_trip():
    value = {
        "points": [np.array([0.1, 0.2, 0.3]), (1, 2)],
        "scalar_f": np.float32(0.5),
        "scalar_i": np.int64(3),
        "flag": np.bool_(True),
        "nan": float("nan"),
        "nested": {"depth": np.full((2, 2), np.nan, dtype=np.float32), "none": None, 4: "int key"},
        "raw": b"\x00\x01\xff",
    }
    decoded = round_trip(value)
    np.testing.assert_array_equal(decoded["points"][0], [0.1, 0.2, 0.3])
    assert decoded["points"][1] == [1, 2]
    assert decoded["scalar_f"] == 0.5 and type(decoded["scalar_f"]) is float
    assert decoded["scalar_i"] == 3 and type(decoded["scalar_i"]) is int
    assert decoded["flag"] is True
    assert math.isnan(decoded["nan"])
    assert np.isnan(decoded["nested"]["depth"]).all() and decoded["nested"]["depth"].dtype == np.float32
    assert decoded["nested"]["none"] is None
    assert decoded["nested"]["4"] == "int key"
    assert decoded["raw"] == b"\x00\x01\xff"


def test_frame_round_trips_as_a_frame():
    intrinsics = Intrinsics(width=4, height=2, fx=500.0, fy=501.0, cx=2.0, cy=1.0)
    frame = Frame(
        camera="chest",
        frame_id="chest_optical",
        robot_frame="base_link",
        timestamp="2026-12-03T00:00:00Z",
        capture_index=12,
        rgb=np.arange(24, dtype=np.uint8).reshape(2, 4, 3),
        color_intrinsics=intrinsics,
        T_base_camera=np.eye(4),
        depth=np.array([[0.5, np.nan], [1.0, 2.0]], dtype=np.float32),
        depth_intrinsics=intrinsics.scaled_to(2, 2),
        notes=("a",),
    )
    decoded = round_trip({"frame": frame, "intrinsics": intrinsics})
    assert isinstance(decoded["frame"], Frame)
    assert decoded["intrinsics"] == intrinsics
    np.testing.assert_array_equal(decoded["frame"].rgb, frame.rgb)
    np.testing.assert_array_equal(decoded["frame"].depth, frame.depth)
    assert decoded["frame"].depth_intrinsics == frame.depth_intrinsics
    assert decoded["frame"].capture_index == 12 and decoded["frame"].notes == ("a",)


def test_object_arrays_and_unknown_types_are_refused():
    with pytest.raises(protocol.ProtocolError, match="dtype object"):
        protocol.dumps(protocol.reply_result(1, np.array([object()], dtype=object)))
    with pytest.raises(protocol.ProtocolError, match="cannot travel"):
        protocol.dumps(protocol.reply_result(1, object()))


def test_a_pickled_array_payload_is_refused():
    import base64

    # An .npy of dtype object holds a pickle; the decoder never loads one.
    buffer = io.BytesIO()
    np.save(buffer, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    line = json.dumps(
        {"type": "reply", "id": 1, "result": {"__ndarray__": base64.b64encode(buffer.getvalue()).decode()}}
    ).encode()
    with pytest.raises(protocol.ProtocolError, match="malformed ndarray"):
        protocol.loads(line)


def test_size_bound(monkeypatch):
    monkeypatch.setattr(protocol, "MAX_MESSAGE_BYTES", 10_000)
    protocol.dumps(protocol.reply_result(1, np.zeros(1000, dtype=np.uint8)))
    with pytest.raises(protocol.MessageTooLarge, match="exceeds the worker pipe's bound"):
        protocol.dumps(protocol.reply_result(1, np.zeros(10_000, dtype=np.uint8)))
    with pytest.raises(protocol.MessageTooLarge):
        protocol.loads(b"x" * 10_001)
    stream = io.BytesIO(b'{"type": "reply", "id": 1, "result": "' + b"y" * 20_000 + b'"}\n')
    with pytest.raises(protocol.MessageTooLarge):
        protocol.read_message(stream)


def test_the_default_bound_carries_a_camera_frame():
    assert protocol.MAX_MESSAGE_BYTES == 64 * 1024 * 1024
    rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
    depth = np.zeros((720, 1280), dtype=np.float32)
    assert len(protocol.dumps(protocol.reply_result(1, {"rgb": rgb, "depth": depth}))) < protocol.MAX_MESSAGE_BYTES


def test_stream_framing():
    stream = io.BytesIO()
    protocol.write_message(stream, protocol.cell(1, "x = 1"))
    protocol.write_message(stream, protocol.request(2, "robot.state", {"a": np.ones(2)}))
    stream.seek(0)
    first = protocol.read_message(stream)
    second = protocol.read_message(stream)
    assert first == {"type": "cell", "id": 1, "code": "x = 1"}
    assert second["op"] == "robot.state"
    np.testing.assert_array_equal(second["args"]["a"], [1.0, 1.0])
    assert protocol.read_message(stream) is None
    with pytest.raises(protocol.ProtocolError, match="ended in the middle"):
        protocol.read_message(io.BytesIO(b'{"type": "cell"'))


@pytest.mark.parametrize(
    "message, match",
    [
        ({"type": "nope"}, "unknown message type"),
        ({"type": "cell", "id": 1}, "lacks 'code'"),
        ({"type": "cell", "id": True, "code": ""}, "has type bool"),
        ({"type": "request", "id": 1, "op": "x", "args": []}, "'args'"),
        ({"type": "reply", "id": 1}, "exactly one"),
        ({"type": "reply", "id": 1, "result": 1, "error": {}}, "exactly one"),
        ({"type": "reply", "id": 1, "error": {"kind": "robot"}}, "reply error needs"),
        (
            {"type": "cell_result", "id": 1, "ok": True, "stdout": "", "stderr": "", "value": None,
             "duration_s": 0.1, "error": {"type": "X"}},
            "cell_result error needs",
        ),
    ],
)
def test_validation(message, match):
    with pytest.raises(protocol.ProtocolError, match=match):
        protocol.validate(message)


def test_message_constructors_validate():
    for message in (
        protocol.cell(1, "pass"),
        protocol.reply_result(1, None),
        protocol.reply_error(1, kind="robot", operation="robot.move_arm", outcome="refused", failure_kind="leased",
                             message="leased"),
        protocol.request(1, "robot.state", {}),
        protocol.ready(1, "3.12", ["robot"], {}),
        protocol.cell_result(1, ok=False, stdout="", stderr="", error={"type": "E", "message": "", "traceback": ""},
                             value=None, duration_s=0.0),
    ):
        protocol.validate(message)
        assert protocol.loads(protocol.dumps(message))["type"] == message["type"]


def test_non_json_line():
    with pytest.raises(protocol.ProtocolError, match="not JSON"):
        protocol.loads(b"{nope\n")
    with pytest.raises(protocol.ProtocolError, match="JSON object"):
        protocol.loads(b"[1]\n")


@pytest.mark.parametrize(
    ("tagged", "match"),
    [
        ({"__frame__": {}}, "malformed frame"),
        ({"__frame__": {"camera": 3}}, "malformed frame"),
        ({"__intrinsics__": {}}, "malformed intrinsics"),
        ({"__intrinsics__": "not a mapping"}, "malformed intrinsics"),
        ({"__frame__": {"camera": "c", "frame_id": "f", "robot_frame": "r", "timestamp": "t", "capture_index": float("inf")}}, "malformed frame"),
    ],
)
def test_a_malformed_tagged_value_is_a_protocol_error(tagged, match):
    # A cell can send any JSON value as an argument: the host must refuse a
    # frame or intrinsics form that lacks fields as it refuses any other
    # malformed line, never with an error the worker host does not handle.
    line = json.dumps({"type": "request", "id": 1, "op": "robot.capture", "args": {"camera": tagged}}).encode() + b"\n"
    with pytest.raises(protocol.ProtocolError, match=match):
        protocol.loads(line)


def test_a_line_nested_too_deeply_is_a_protocol_error():
    # A cell can write a raw line to the pipe: nesting past the recursion
    # limit must fail that line, not the host.
    line = b'{"type": "request", "id": 1, "op": "robot.state", "args": {"x": ' + b"[" * 100000 + b"]" * 100000 + b"}}\n"
    with pytest.raises(protocol.ProtocolError, match="nested too deeply"):
        protocol.loads(line)


@pytest.mark.parametrize("kind", [[], {"a": 1}])
def test_an_unhashable_type_is_a_protocol_error(kind):
    with pytest.raises(protocol.ProtocolError, match="unknown message type"):
        protocol.validate({"type": kind})
    with pytest.raises(protocol.ProtocolError, match="unknown message type"):
        protocol.loads(json.dumps({"type": kind}).encode() + b"\n")


def test_an_integer_over_the_digit_limit_is_a_protocol_error():
    line = b'{"type": "request", "id": ' + b"1" * 5000 + b', "op": "robot.state", "args": {}}\n'
    with pytest.raises(protocol.ProtocolError, match="not JSON"):
        protocol.loads(line)


def test_a_duration_too_large_for_a_float_is_a_protocol_error():
    message = {"type": "cell_result", "id": 1, "ok": True, "stdout": "", "stderr": "", "value": None,
               "duration_s": 10**400}
    with pytest.raises(protocol.ProtocolError, match="must be finite"):
        protocol.validate(message)

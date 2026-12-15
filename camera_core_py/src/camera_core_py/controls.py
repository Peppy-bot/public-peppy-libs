"""The setting a camera request asks of a control that runs either on its own or
at a setpoint (exposure, white balance), with the rule and the messages of
camera_core's controls module, which the Rust camera nodes share."""

from camera_core_py.rust_quotes import quoted

# The value a control service answers when the control has no current value to
# report, such as a control the driver runs in an automatic mode.
VALUE_UNAVAILABLE = -1


class SettingError(ValueError):
    """Why a request asks no setting of a control: a camera node gives its
    message in an error reply with `rejected`."""


def setpoint_of_request(mode: str, setpoint: int | None, field: str) -> int | None:
    """The setpoint a request asks of a control, or None for its auto mode: the
    request's field `mode` spells `mode` and its optional field `field` holds
    `setpoint`. The mode is exactly "auto" or "manual", as the camera contracts
    spell it; manual mode requires the setpoint and auto mode takes none."""

    match mode, setpoint:
        case "auto", None:
            return None
        case "manual", int():
            return setpoint
        case "auto", _:
            raise SettingError(f"auto mode takes no `{field}`: leave it out")
        case "manual", None:
            raise SettingError(f"manual mode requires `{field}`")
        case _:
            raise SettingError(f'`mode` must be "auto" or "manual", got {quoted(mode)}')

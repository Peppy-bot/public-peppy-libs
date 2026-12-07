"""The types of drive_controls_py, the extension module built from src/lib.rs."""

from collections.abc import Callable, Iterable
from typing import ClassVar, Final, final

WINDOW_NS: Final[int]

def window_ends_ns(last_sent_ns: int, loop_step_ns: int) -> int: ...

@final
class LiftStep:
    """A step of the lift: up or down."""

    __hash__: ClassVar[None]  # type: ignore[assignment]
    UP: ClassVar[LiftStep]
    DOWN: ClassVar[LiftStep]
    def __int__(self) -> int: ...
    @staticmethod
    def of(lift: float) -> LiftStep | None: ...

STICK_REST_BAND: Final[float]

@final
class OneAxisStick:
    def __new__(cls) -> OneAxisStick: ...
    def register(self, turn: float, lift: float) -> tuple[float, LiftStep | None]: ...

@final
class LiftLimits:
    __hash__: ClassVar[None]  # type: ignore[assignment]
    @staticmethod
    def parse(
        lower_limit: float, upper_limit: float, max_velocity: float
    ) -> LiftLimits: ...

@final
class LiftDescription:
    __hash__: ClassVar[None]  # type: ignore[assignment]
    @staticmethod
    def parse(
        limits: LiftLimits, named_states: Iterable[float], step_length: float
    ) -> LiftDescription: ...

@final
class DescriptionRead:
    __hash__: ClassVar[None]  # type: ignore[assignment]
    @staticmethod
    def unread() -> DescriptionRead: ...
    @staticmethod
    def read(description: LiftDescription) -> DescriptionRead: ...
    @staticmethod
    def unreadable(why: str) -> DescriptionRead: ...

@final
class LiftReport:
    __hash__: ClassVar[None]  # type: ignore[assignment]
    @staticmethod
    def parse(joint_position: float, arrived_ns: int) -> LiftReport: ...

@final
class LiftView:
    __hash__: ClassVar[None]  # type: ignore[assignment]
    @staticmethod
    def no_lift() -> LiftView: ...
    @staticmethod
    def of(
        description: DescriptionRead,
        report: LiftReport | None,
        stream_ends_ns: int | None,
        now_ns: int,
    ) -> LiftView: ...

@final
class StepGoal:
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __new__(
        cls,
        *,
        joint_position: float,
        duration_s: float,
        settle_tolerance_m: float,
        settle_timeout_s: float,
    ) -> StepGoal: ...
    @property
    def joint_position(self) -> float: ...
    @property
    def duration_s(self) -> float: ...
    @property
    def settle_tolerance_m(self) -> float: ...
    @property
    def settle_timeout_s(self) -> float: ...

@final
class LiftOrder:
    __hash__: ClassVar[None]  # type: ignore[assignment]
    @staticmethod
    def send(goal: StepGoal) -> LiftOrder: ...
    @staticmethod
    def cancel() -> LiftOrder: ...
    @property
    def goal(self) -> StepGoal | None: ...

@final
class StepEnd:
    __hash__: ClassVar[None]  # type: ignore[assignment]
    @staticmethod
    def completed() -> StepEnd: ...
    @staticmethod
    def cancelled(reason: str) -> StepEnd: ...
    @staticmethod
    def failed(why: str) -> StepEnd: ...

@final
class LiftLine:
    __hash__: ClassVar[None]  # type: ignore[assignment]
    @property
    def name(self) -> str: ...
    @property
    def target(self) -> float | None: ...
    @property
    def why(self) -> str | None: ...

@final
class LiftSteps:
    def __new__(cls, warn: Callable[[str], object]) -> LiftSteps: ...
    def step(self, held: LiftStep | None, view: LiftView) -> LiftOrder | None: ...
    def answered(self, why: str | None) -> LiftOrder | None: ...
    def ended(self, end: StepEnd) -> None: ...
    def line(self, view: LiftView) -> LiftLine | None: ...

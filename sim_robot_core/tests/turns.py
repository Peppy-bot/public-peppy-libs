"""The turns of the writers of an endpoint, as peppylib gives them with each
command."""

from __future__ import annotations

from contextlib import nullcontext


class Turn:
    """One stay of one writer, which `end` ends."""

    def __init__(self, writer: str = "alpha_backbone_inst") -> None:
        self.writer = writer
        self._active = True

    def end(self) -> None:
        self._active = False

    def is_active(self) -> bool:
        return self._active

    def try_apply(self):
        return nullcontext() if self._active else None

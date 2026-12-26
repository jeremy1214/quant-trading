from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from txf_kronos.core.types import DecisionCard


@runtime_checkable
class Notifier(Protocol):
    """V2 delivery hook interface for outbound DecisionCard notifications."""

    def send_decision_card(
        self, card: DecisionCard, chart_png_path: Path | None = None
    ) -> None: ...

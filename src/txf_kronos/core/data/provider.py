from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

from txf_kronos.core.types import Bar


@runtime_checkable
class DataProvider(Protocol):
    def fetch_bars(
        self, start: datetime | None = None, end: datetime | None = None
    ) -> list[Bar]: ...

    def get_latest_closed_bar(self) -> Bar | None: ...

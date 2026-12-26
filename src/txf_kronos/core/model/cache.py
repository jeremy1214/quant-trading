from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from txf_kronos.core.storage.sqlite_store import SQLiteStore
from txf_kronos.core.types import ForecastPaths

_BASE_CONTEXT_COLS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True, slots=True)
class CacheKey:
    model_id: str
    bar_close_ts: str
    context_sha256: str
    pred_len: int
    sample_count: int
    temperature: float
    top_p: float
    seed: int | None


def compute_context_sha256(context_df: pd.DataFrame) -> str:
    """Hash rounded local-adjusted OHLCV(+amount) context deterministically."""
    missing = [col for col in _BASE_CONTEXT_COLS if col not in context_df.columns]
    if missing:
        raise ValueError(f"Missing required context columns: {missing}")

    cols = list(_BASE_CONTEXT_COLS)
    if "amount" in context_df.columns:
        cols.append("amount")

    arr = np.round(context_df[cols].to_numpy(dtype=np.float64), decimals=4)
    # Canonicalize -0.0 and NaN bit patterns before hashing.
    arr[arr == 0.0] = 0.0
    if np.isnan(arr).any():
        arr[np.isnan(arr)] = np.nan
    arr = np.ascontiguousarray(arr, dtype="<f8")

    digest = hashlib.sha256()
    header = f"{','.join(cols)}|{arr.shape[0]}x{arr.shape[1]}|"
    digest.update(header.encode("utf-8"))
    digest.update(arr.tobytes())
    return digest.hexdigest()


def _cache_key_digest(key: CacheKey) -> str:
    payload = json.dumps(
        [
            key.model_id,
            key.bar_close_ts,
            key.context_sha256,
            int(key.pred_len),
            int(key.sample_count),
            float(key.temperature),
            float(key.top_p),
            None if key.seed is None else int(key.seed),
        ],
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class InferenceCache:
    """Persistent SQLite-backed cache for Kronos forecast sample paths."""

    def __init__(self, store: SQLiteStore) -> None:
        self.store = store

    def get(self, key: CacheKey) -> ForecastPaths | None:
        return self.store.get_cached_forecast(_cache_key_digest(key))

    def put(self, key: CacheKey, forecast: ForecastPaths) -> None:
        self.store.put_cached_forecast(
            _cache_key_digest(key),
            {
                "model_id": key.model_id,
                "bar_close_ts": key.bar_close_ts,
                "context_sha256": key.context_sha256,
                "pred_len": key.pred_len,
                "sample_count": key.sample_count,
                "temperature": key.temperature,
                "top_p": key.top_p,
                "seed": key.seed,
            },
            forecast,
        )

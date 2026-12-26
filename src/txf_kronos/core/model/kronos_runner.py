from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from txf_kronos.core.config import ModelConfig
from txf_kronos.core.data.rollover import build_local_context_window
from txf_kronos.core.data.txf_session import (
    next_txf_1h_close_timestamps,
    to_taipei_ts,
)
from txf_kronos.core.model.cache import (
    CacheKey,
    InferenceCache,
    compute_context_sha256,
)
from txf_kronos.core.types import Bar, ForecastPaths

_FEATURE_COLS = ("open", "high", "low", "close", "volume", "amount")
_EPS = np.float32(1e-5)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    model_id: str
    tokenizer_id: str
    max_context: int


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "Kronos-mini": ModelSpec(
        name="Kronos-mini",
        model_id="NeoQuasar/Kronos-mini",
        tokenizer_id="NeoQuasar/Kronos-Tokenizer-2k",
        max_context=2048,
    ),
    "Kronos-small": ModelSpec(
        name="Kronos-small",
        model_id="NeoQuasar/Kronos-small",
        tokenizer_id="NeoQuasar/Kronos-Tokenizer-base",
        max_context=512,
    ),
    "Kronos-base": ModelSpec(
        name="Kronos-base",
        model_id="NeoQuasar/Kronos-base",
        tokenizer_id="NeoQuasar/Kronos-Tokenizer-base",
        max_context=512,
    ),
}


@runtime_checkable
class ForecastBackend(Protocol):
    def sample_ohlc_paths(
        self,
        context_df: pd.DataFrame,
        x_timestamps: pd.Series,
        y_timestamps: pd.Series,
        pred_len: int,
        sample_count: int,
        temperature: float,
        top_p: float,
        seed: int | None,
    ) -> np.ndarray: ...


def _prepare_feature_matrix(context_df: pd.DataFrame) -> np.ndarray:
    work = pd.DataFrame(index=context_df.index)
    for col in _FEATURE_COLS:
        if col in context_df.columns:
            work[col] = pd.to_numeric(context_df[col], errors="coerce")
        else:
            work[col] = np.nan
    for col in ("open", "high", "low", "close", "volume"):
        work[col] = work[col].fillna(0.0)
    if work["amount"].isna().all():
        work["amount"] = work["volume"] * work[["open", "high", "low", "close"]].mean(axis=1)
    else:
        work["amount"] = work["amount"].fillna(0.0)
    return work.to_numpy(dtype=np.float32)


class KronosBackend:
    """Lazy-loading wrapper around official Kronos batched autoregressive sampling."""

    def __init__(
        self,
        spec: ModelSpec,
        device: str = "auto",
        micro_batch_size: int = 32,
    ) -> None:
        if micro_batch_size < 1:
            raise ValueError(f"micro_batch_size must be >= 1, got {micro_batch_size}")
        self.spec = spec
        self.device = device
        self.micro_batch_size = micro_batch_size
        self._runtime: tuple[Any, Any, Any, Any, Any, str] | None = None

    def _ensure_loaded(self) -> tuple[Any, Any, Any, Any, Any, str]:
        if self._runtime is not None:
            return self._runtime

        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is not installed. Install PyTorch with CUDA 12.8+ "
                "(e.g. for RTX 5060 Blackwell) before running KronosBackend."
            ) from exc

        try:
            from model.kronos import (
                Kronos,
                KronosTokenizer,
                auto_regressive_inference,
                calc_time_stamps,
            )
        except ImportError:
            try:
                from kronos import (  # type: ignore[no-redef]
                    Kronos,
                    KronosTokenizer,
                    auto_regressive_inference,
                    calc_time_stamps,
                )
            except ImportError as exc:
                raise RuntimeError(
                    "Official Kronos package ('model.kronos' or 'kronos') is not installed. "
                    "Install or add shiyu-coder/Kronos to PYTHONPATH before running KronosBackend."
                ) from exc

        resolved_device = (
            ("cuda:0" if torch.cuda.is_available() else "cpu")
            if self.device == "auto"
            else self.device
        )
        tokenizer = (
            KronosTokenizer.from_pretrained(self.spec.tokenizer_id)
            .to(resolved_device)
            .eval()
        )
        model = Kronos.from_pretrained(self.spec.model_id).to(resolved_device).eval()
        self._runtime = (
            torch,
            tokenizer,
            model,
            auto_regressive_inference,
            calc_time_stamps,
            resolved_device,
        )
        return self._runtime

    def sample_ohlc_paths(
        self,
        context_df: pd.DataFrame,
        x_timestamps: pd.Series,
        y_timestamps: pd.Series,
        pred_len: int,
        sample_count: int,
        temperature: float,
        top_p: float,
        seed: int | None,
    ) -> np.ndarray:
        if pred_len < 1 or sample_count < 1:
            raise ValueError(
                f"pred_len and sample_count must be >= 1, got {pred_len}, {sample_count}"
            )

        (
            torch,
            tokenizer,
            model,
            auto_regressive_inference,
            calc_time_stamps,
            resolved_device,
        ) = self._ensure_loaded()

        x = _prepare_feature_matrix(context_df)
        x_mean = x.mean(axis=0)
        x_std = x.std(axis=0)
        x_norm = np.clip((x - x_mean) / (x_std + _EPS), -5.0, 5.0).astype(np.float32)

        x_stamp = np.asarray(
            calc_time_stamps(pd.Series(pd.to_datetime(x_timestamps))), dtype=np.float32
        )
        y_stamp = np.asarray(
            calc_time_stamps(pd.Series(pd.to_datetime(y_timestamps))), dtype=np.float32
        )

        x_base = torch.from_numpy(x_norm[None, :, :]).to(resolved_device)
        xs_base = torch.from_numpy(x_stamp[None, :, :]).to(resolved_device)
        ys_base = torch.from_numpy(y_stamp[None, :, :]).to(resolved_device)

        if seed is not None:
            torch.manual_seed(seed)
            if str(resolved_device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        chunks: list[np.ndarray] = []
        produced = 0
        with torch.no_grad():
            while produced < sample_count:
                batch_n = min(self.micro_batch_size, sample_count - produced)
                preds = auto_regressive_inference(
                    tokenizer,
                    model,
                    x_base.repeat(batch_n, 1, 1),
                    xs_base.repeat(batch_n, 1, 1),
                    ys_base.repeat(batch_n, 1, 1),
                    max_context=self.spec.max_context,
                    pred_len=pred_len,
                    clip=5,
                    T=temperature,
                    top_k=0,
                    top_p=top_p,
                    # sample_count=1 keeps each batch row as an un-averaged path.
                    sample_count=1,
                    verbose=False,
                )
                preds_np = (
                    preds.cpu().numpy()
                    if hasattr(preds, "cpu")
                    else np.asarray(preds, dtype=np.float32)
                )
                ohlc = (
                    preds_np[:, -pred_len:, :4] * (x_std[:4] + _EPS) + x_mean[:4]
                ).astype(np.float32)
                chunks.append(ohlc)
                produced += batch_n

        return np.concatenate(chunks, axis=0).astype(np.float32)


class KronosRunner:
    """Orchestrates TXF local-adjusted context, cache lookup, and multi-path sampling."""

    def __init__(
        self,
        config: ModelConfig,
        cache: InferenceCache | None = None,
        backend: ForecastBackend | None = None,
    ) -> None:
        if config.name not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model {config.name!r}; expected one of {tuple(MODEL_REGISTRY)}"
            )
        self.config = config
        self.spec = MODEL_REGISTRY[config.name]
        self.cache = cache
        self.backend: ForecastBackend = (
            backend
            if backend is not None
            else KronosBackend(self.spec, device=config.device)
        )
        self._cutoff_date = date.fromisoformat(config.training_cutoff_date)

    def is_before_training_cutoff(self, ts: datetime) -> bool:
        return to_taipei_ts(ts).date() < self._cutoff_date

    def forecast_at(self, bars: list[Bar], end_idx: int) -> ForecastPaths:
        if not bars or not (0 <= end_idx < len(bars)):
            raise ValueError(
                f"end_idx {end_idx} out of range for {len(bars)} bars"
            )

        context_df = build_local_context_window(
            bars, end_idx, max_len=self.spec.max_context
        )
        bar_close_ts = to_taipei_ts(bars[end_idx].close_ts)
        key = CacheKey(
            model_id=self.config.name,
            bar_close_ts=bar_close_ts.isoformat(),
            context_sha256=compute_context_sha256(context_df),
            pred_len=self.config.pred_len,
            sample_count=self.config.sample_count,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            seed=self.config.seed,
        )
        if self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                return cached

        future_timestamps = next_txf_1h_close_timestamps(
            bar_close_ts, self.config.pred_len
        )
        raw_paths = self.backend.sample_ohlc_paths(
            context_df=context_df,
            x_timestamps=pd.Series(context_df["timestamp"]),
            y_timestamps=pd.Series(future_timestamps),
            pred_len=self.config.pred_len,
            sample_count=self.config.sample_count,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            seed=self.config.seed,
        )
        paths = np.asarray(raw_paths, dtype=np.float32)
        expected_shape = (self.config.sample_count, self.config.pred_len, 4)
        if paths.shape != expected_shape:
            raise ValueError(
                f"Backend returned shape {paths.shape}, expected {expected_shape}"
            )

        forecast = ForecastPaths(
            model_name=self.config.name,
            bar_close_ts=bar_close_ts,
            future_timestamps=future_timestamps,
            ohlc_paths=paths,
        )
        if self.cache is not None:
            self.cache.put(key, forecast)
        return forecast

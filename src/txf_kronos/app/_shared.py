from __future__ import annotations

import hashlib
import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from txf_kronos.core.config import AppConfig, load_config
from txf_kronos.core.events.calendar import EventCalendar
from txf_kronos.core.model.cache import InferenceCache
from txf_kronos.core.model.kronos_runner import MODEL_REGISTRY, KronosRunner
from txf_kronos.core.storage.sqlite_store import SQLiteStore

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"
MODEL_CHOICES: tuple[str, ...] = tuple(MODEL_REGISTRY.keys())
CONTRACT_TYPES: tuple[str, ...] = ("TMF", "MXF", "TXF")
DEVIATION_TAGS: tuple[str, ...] = (
    "照表操作",
    "猶豫漏單",
    "提早平倉",
    "違規扛單",
    "事件觀望",
)


def resolve_repo_path(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


def load_runtime() -> tuple[AppConfig, SQLiteStore, EventCalendar]:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    store = SQLiteStore(resolve_repo_path(cfg.storage.db_path))
    store.init_schema()
    calendar = EventCalendar.from_csv(resolve_repo_path(cfg.storage.events_csv))
    return cfg, store, calendar


def probe_gpu_status() -> tuple[bool, str]:
    """Check PyTorch CUDA and official Kronos package readiness without raising."""
    has_torch = importlib.util.find_spec("torch") is not None
    has_kronos = (
        (
            importlib.util.find_spec("model") is not None
            and importlib.util.find_spec("model.kronos") is not None
        )
        or importlib.util.find_spec("kronos") is not None
    )
    if not has_torch:
        return False, "未安裝 PyTorch（可先使用 Demo 模擬後端探索儀表板）"
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        device_label = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    except Exception as exc:  # pragma: no cover - defensive runtime check
        return False, f"PyTorch 初始化失敗：{exc}"
    if not has_kronos:
        return False, f"已偵測 PyTorch ({device_label})，但尚未安裝 Kronos 套件"
    if not cuda_ok:
        return False, "已安裝 PyTorch/Kronos，但未偵測到 CUDA GPU（目前僅 CPU）"
    return True, f"CUDA 就緒：{device_label}（Kronos 可執行）"


class DemoForecastBackend:
    """Deterministic local mock backend for UI exploration without PyTorch/weights."""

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
        closes = pd.to_numeric(context_df["close"], errors="coerce").dropna().to_numpy(dtype=float)
        highs = pd.to_numeric(context_df["high"], errors="coerce").dropna().to_numpy(dtype=float)
        lows = pd.to_numeric(context_df["low"], errors="coerce").dropna().to_numpy(dtype=float)
        last_close = float(closes[-1]) if len(closes) else 22000.0

        recent_n = min(len(closes), 14)
        if recent_n >= 2:
            bar_ranges = np.maximum(1.0, highs[-recent_n:] - lows[-recent_n:])
            sigma = max(12.0, float(np.mean(bar_ranges)) * 0.45)
            momentum = float(closes[-1] - closes[-recent_n]) / max(1, recent_n - 1)
            drift = float(np.clip(momentum * 1.6, -sigma * 0.9, sigma * 0.9))
        else:
            sigma = 25.0
            drift = 10.0

        last_ts = str(x_timestamps.iloc[-1]) if len(x_timestamps) else ""
        token = f"{seed or 0}|{len(context_df)}|{last_close:.2f}|{last_ts}".encode("utf-8")
        digest_seed = int.from_bytes(hashlib.blake2b(token, digest_size=8).digest(), "little")
        rng = np.random.default_rng(digest_seed)

        scale = max(0.2, float(temperature))
        paths = np.zeros((sample_count, pred_len, 4), dtype=np.float32)
        for i in range(sample_count):
            prev_c = last_close
            for h in range(pred_len):
                step_ret = float(rng.normal(drift, sigma * scale * 0.75))
                next_c = prev_c + step_ret
                wick_up = abs(float(rng.normal(0.0, sigma * 0.3)))
                wick_dn = abs(float(rng.normal(0.0, sigma * 0.3)))
                paths[i, h, 0] = prev_c
                paths[i, h, 1] = max(prev_c, next_c) + wick_up
                paths[i, h, 2] = min(prev_c, next_c) - wick_dn
                paths[i, h, 3] = next_c
                prev_c = next_c
        return paths


def build_runner(
    cfg: AppConfig,
    store: SQLiteStore,
    model_name: str,
    use_demo: bool,
    *,
    pred_len: int | None = None,
    sample_count: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    seed: int | None = None,
) -> KronosRunner:
    model_cfg = replace(
        cfg.model,
        name=model_name,
        pred_len=cfg.model.pred_len if pred_len is None else int(pred_len),
        sample_count=cfg.model.sample_count if sample_count is None else int(sample_count),
        temperature=cfg.model.temperature if temperature is None else float(temperature),
        top_p=cfg.model.top_p if top_p is None else float(top_p),
        seed=cfg.model.seed if seed is None else seed,
    )
    if use_demo:
        # Never write Demo paths into the real Kronos inference cache.
        return KronosRunner(model_cfg, cache=None, backend=DemoForecastBackend())
    return KronosRunner(model_cfg, cache=InferenceCache(store), backend=None)

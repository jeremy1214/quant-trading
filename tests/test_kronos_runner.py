from __future__ import annotations

import builtins
from datetime import datetime
from types import ModuleType
import sys

import numpy as np
import pandas as pd
import pytest

from txf_kronos.core.config import ModelConfig
from txf_kronos.core.data.txf_session import TAIPEI_TZ
from txf_kronos.core.model.cache import InferenceCache
from txf_kronos.core.model.kronos_runner import (
    MODEL_REGISTRY,
    ForecastBackend,
    KronosBackend,
    KronosRunner,
    ModelSpec,
)
from txf_kronos.core.storage.sqlite_store import SQLiteStore
from txf_kronos.core.types import Bar


class FakeBackend:
    def __init__(self) -> None:
        self.calls = 0
        self.last_context_len = 0
        self.last_x_timestamps: pd.Series | None = None
        self.last_y_timestamps: pd.Series | None = None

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
        self.calls += 1
        self.last_context_len = len(context_df)
        self.last_x_timestamps = x_timestamps
        self.last_y_timestamps = y_timestamps
        last_close = float(context_df["close"].iloc[-1])
        rng = np.random.default_rng(0 if seed is None else seed)
        deltas = rng.normal(10.0, 20.0, size=(sample_count, pred_len, 4)).astype(
            np.float32
        )
        return (last_close + np.cumsum(deltas, axis=1)).astype(np.float32)


def test_model_registry_pairs_correct_tokenizers_and_context_limits() -> None:
    assert set(MODEL_REGISTRY) == {"Kronos-mini", "Kronos-small", "Kronos-base"}
    assert MODEL_REGISTRY["Kronos-mini"] == ModelSpec(
        name="Kronos-mini",
        model_id="NeoQuasar/Kronos-mini",
        tokenizer_id="NeoQuasar/Kronos-Tokenizer-2k",
        max_context=2048,
    )
    assert MODEL_REGISTRY["Kronos-small"] == ModelSpec(
        name="Kronos-small",
        model_id="NeoQuasar/Kronos-small",
        tokenizer_id="NeoQuasar/Kronos-Tokenizer-base",
        max_context=512,
    )
    assert MODEL_REGISTRY["Kronos-base"] == ModelSpec(
        name="Kronos-base",
        model_id="NeoQuasar/Kronos-base",
        tokenizer_id="NeoQuasar/Kronos-Tokenizer-base",
        max_context=512,
    )


def test_future_timestamps_skip_market_closures_and_weekends_and_short_history(
    tmp_path,
) -> None:
    # Review Focus #3: 2-bar history ending Sat 03:00 ->
    # Sat 04:00, Sat 05:00, Mon 09:45, Mon 10:45, Mon 11:45, Mon 12:45
    bars = [
        Bar(
            close_ts=datetime(2026, 7, 4, 2, 0, tzinfo=TAIPEI_TZ),
            raw_open=22000.0,
            raw_high=22020.0,
            raw_low=21990.0,
            raw_close=22010.0,
            volume=100.0,
            amount=None,
            contract="TXF202607",
            cum_roll_offset=0.0,
            is_rollover_bar=False,
            session="NIGHT",
        ),
        Bar(
            close_ts=datetime(2026, 7, 4, 3, 0, tzinfo=TAIPEI_TZ),
            raw_open=22010.0,
            raw_high=22030.0,
            raw_low=22000.0,
            raw_close=22020.0,
            volume=120.0,
            amount=None,
            contract="TXF202607",
            cum_roll_offset=0.0,
            is_rollover_bar=False,
            session="NIGHT",
        ),
    ]
    store = SQLiteStore(tmp_path / "c.db")
    store.init_schema()
    fake = FakeBackend()
    assert isinstance(fake, ForecastBackend)

    runner = KronosRunner(
        ModelConfig(
            name="Kronos-small",
            pred_len=6,
            sample_count=15,
            seed=7,
            training_cutoff_date="2025-07-01",
        ),
        InferenceCache(store),
        backend=fake,
    )
    fc1 = runner.forecast_at(bars, end_idx=1)
    fc2 = runner.forecast_at(bars, end_idx=1)

    assert fake.calls == 1
    assert fake.last_context_len == 2
    assert fc1.model_name == "Kronos-small"
    assert fc1.bar_close_ts == bars[1].close_ts
    assert fc1.ohlc_paths.shape == (15, 6, 4)
    assert fc1.ohlc_paths.dtype == np.float32
    assert [ts.strftime("%a %H:%M") for ts in fc1.future_timestamps] == [
        "Sat 04:00",
        "Sat 05:00",
        "Mon 09:45",
        "Mon 10:45",
        "Mon 11:45",
        "Mon 12:45",
    ]
    np.testing.assert_array_equal(fc2.ohlc_paths, fc1.ohlc_paths)

    assert runner.is_before_training_cutoff(
        datetime(2025, 6, 1, 9, 45, tzinfo=TAIPEI_TZ)
    ) is True
    assert runner.is_before_training_cutoff(
        datetime(2025, 7, 1, 9, 45, tzinfo=TAIPEI_TZ)
    ) is False
    assert runner.is_before_training_cutoff(
        datetime(2026, 7, 4, 3, 0, tzinfo=TAIPEI_TZ)
    ) is False


def test_unknown_model_and_bad_end_idx_raise_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        KronosRunner(ModelConfig(name="Kronos-huge"), backend=FakeBackend())

    runner = KronosRunner(ModelConfig(name="Kronos-small"), backend=FakeBackend())
    bar = Bar(
        close_ts=datetime(2026, 7, 1, 9, 45, tzinfo=TAIPEI_TZ),
        raw_open=22000.0,
        raw_high=22020.0,
        raw_low=21990.0,
        raw_close=22010.0,
        volume=100.0,
    )
    with pytest.raises(ValueError, match="end_idx"):
        runner.forecast_at([], end_idx=0)
    with pytest.raises(ValueError, match="end_idx"):
        runner.forecast_at([bar], end_idx=-1)
    with pytest.raises(ValueError, match="end_idx"):
        runner.forecast_at([bar], end_idx=1)


def test_context_truncates_to_max_context_and_validates_backend_shape() -> None:
    base_ts = pd.date_range("2026-06-01 09:45", periods=600, freq="1h", tz=TAIPEI_TZ)
    bars = [
        Bar(
            close_ts=ts.to_pydatetime(),
            raw_open=22000.0 + i,
            raw_high=22010.0 + i,
            raw_low=21990.0 + i,
            raw_close=22005.0 + i,
            volume=100.0,
        )
        for i, ts in enumerate(base_ts)
    ]
    fake = FakeBackend()
    runner = KronosRunner(
        ModelConfig(name="Kronos-small", pred_len=4, sample_count=12, seed=42),
        backend=fake,
    )
    fc = runner.forecast_at(bars, end_idx=599)
    assert fake.last_context_len == 512
    assert fc.ohlc_paths.shape == (12, 4, 4)
    # Individual paths must remain distinct (not collapsed/averaged)
    assert np.std(fc.ohlc_paths[:, -1, 3]) > 0.0

    class BadShapeBackend:
        def sample_ohlc_paths(self, *args, **kwargs) -> np.ndarray:
            return np.zeros((4, 4), dtype=np.float32)

    bad_runner = KronosRunner(
        ModelConfig(name="Kronos-small", pred_len=4, sample_count=12),
        backend=BadShapeBackend(),
    )
    with pytest.raises(ValueError, match="shape"):
        bad_runner.forecast_at(bars[:10], end_idx=9)


def test_kronos_backend_missing_dependency_error_and_micro_batching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Instantiating KronosBackend must NOT import torch or kronos eagerly
    backend = KronosBackend(MODEL_REGISTRY["Kronos-small"], device="cpu", micro_batch_size=32)

    real_import = builtins.__import__

    def fake_missing_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("No module named 'torch'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_missing_torch)
    ctx = pd.DataFrame(
        {
            "timestamp": [
                datetime(2026, 7, 1, 9, 45, tzinfo=TAIPEI_TZ),
                datetime(2026, 7, 1, 10, 45, tzinfo=TAIPEI_TZ),
            ],
            "open": [22000.0, 22010.0],
            "high": [22020.0, 22030.0],
            "low": [21990.0, 22000.0],
            "close": [22010.0, 22020.0],
            "volume": [100.0, 120.0],
            "amount": [np.nan, np.nan],
        }
    )
    with pytest.raises(RuntimeError, match="PyTorch"):
        backend.sample_ohlc_paths(
            ctx,
            pd.Series(ctx["timestamp"]),
            pd.Series([datetime(2026, 7, 1, 11, 45, tzinfo=TAIPEI_TZ)]),
            pred_len=1,
            sample_count=10,
            temperature=1.0,
            top_p=0.9,
            seed=42,
        )

    # Now test micro-batching (50 = 32 + 18) with mocked torch + model.kronos
    monkeypatch.setattr(builtins, "__import__", real_import)

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)
            self.shape = self._arr.shape

        def repeat(self, *sizes: int) -> "_FakeTensor":
            return _FakeTensor(np.tile(self._arr, sizes))

        def to(self, device: str) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    fake_torch = ModuleType("torch")
    fake_torch.cuda = type(
        "Cuda",
        (),
        {"is_available": staticmethod(lambda: False), "manual_seed_all": staticmethod(lambda s: None)},
    )()
    fake_torch.manual_seed = lambda s: None
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    fake_torch.no_grad = lambda: _NoGrad()

    batch_sizes_seen: list[int] = []

    class _FakeLoader:
        @classmethod
        def from_pretrained(cls, repo_id: str):
            obj = cls()
            obj.repo_id = repo_id
            return obj

        def to(self, device: str):
            return self

        def eval(self):
            return self

    def fake_calc_time_stamps(ts_series: pd.Series) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "minute": ts_series.dt.minute,
                "hour": ts_series.dt.hour,
                "weekday": ts_series.dt.day_of_week,
                "day": ts_series.dt.day,
                "month": ts_series.dt.month,
            }
        )

    def fake_auto_regressive_inference(
        tokenizer,
        model,
        x,
        x_stamp,
        y_stamp,
        max_context,
        pred_len,
        clip=5,
        T=1.0,
        top_k=0,
        top_p=0.9,
        sample_count=1,
        verbose=False,
    ):
        assert sample_count == 1
        batch_sizes_seen.append(x.shape[0])
        # Return distinct normalized values per batch row so un-averaged paths differ
        out = np.zeros((x.shape[0], pred_len, 6), dtype=np.float32)
        for b in range(x.shape[0]):
            out[b, :, :4] = 0.05 * (b + 1)
        return out

    fake_model_pkg = ModuleType("model")
    fake_kronos_mod = ModuleType("model.kronos")
    fake_kronos_mod.Kronos = _FakeLoader
    fake_kronos_mod.KronosTokenizer = _FakeLoader
    fake_kronos_mod.auto_regressive_inference = fake_auto_regressive_inference
    fake_kronos_mod.calc_time_stamps = fake_calc_time_stamps
    fake_model_pkg.kronos = fake_kronos_mod

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "model", fake_model_pkg)
    monkeypatch.setitem(sys.modules, "model.kronos", fake_kronos_mod)

    backend2 = KronosBackend(MODEL_REGISTRY["Kronos-small"], device="cpu", micro_batch_size=32)
    y_ts = [
        datetime(2026, 7, 1, 11, 45, tzinfo=TAIPEI_TZ),
        datetime(2026, 7, 1, 12, 45, tzinfo=TAIPEI_TZ),
        datetime(2026, 7, 1, 13, 45, tzinfo=TAIPEI_TZ),
        datetime(2026, 7, 1, 16, 0, tzinfo=TAIPEI_TZ),
    ]
    paths = backend2.sample_ohlc_paths(
        ctx,
        pd.Series(ctx["timestamp"]),
        pd.Series(y_ts),
        pred_len=4,
        sample_count=50,
        temperature=1.0,
        top_p=0.9,
        seed=42,
    )
    assert batch_sizes_seen == [32, 18]
    assert paths.shape == (50, 4, 4)
    assert paths.dtype == np.float32
    # Paths must be un-averaged (distinct values across sample dimension)
    assert len(np.unique(paths[:32, 0, 3])) == 32

"""Tests for the PriceLoader + Fama-French factor loader.

Hermetic: yfinance and requests are monkeypatched. Real-data tests live
in test_integration.py (slow marker) and run against the bundled cache.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from family_office_intel.data import DataError, PriceLoader
from family_office_intel.factors import (
    FactorError,
    fetch_fama_french_daily,
    load_fama_french,
)


# ---------------------------------------------------------------------------
# PriceLoader
# ---------------------------------------------------------------------------


def _write_csv(tmp_path: Path, ticker: str, rows):
    df = pd.DataFrame(rows, columns=["date", "adj_close"])
    df.to_csv(tmp_path / f"{ticker}.csv", index=False)


def test_offline_load_reads_cached_csv(tmp_path):
    _write_csv(tmp_path, "SPY", [("2024-01-02", 470.1), ("2024-01-03", 471.5)])
    loader = PriceLoader(cache_dir=tmp_path, offline=True)
    s = loader.load("SPY")
    assert len(s) == 2
    assert s.iloc[0] == 470.1


def test_offline_load_raises_when_cache_missing(tmp_path):
    loader = PriceLoader(cache_dir=tmp_path, offline=True)
    with pytest.raises(DataError, match="No cached prices"):
        loader.load("XYZ")


def test_offline_refuses_to_refresh(tmp_path):
    loader = PriceLoader(cache_dir=tmp_path, offline=True)
    with pytest.raises(DataError, match="offline mode"):
        loader.refresh(["SPY"])


def test_load_returns_aligns_and_computes_simple_returns(tmp_path):
    _write_csv(tmp_path, "SPY", [("2024-01-02", 100.0), ("2024-01-03", 101.0), ("2024-01-04", 102.0)])
    _write_csv(tmp_path, "AGG", [("2024-01-02", 90.0), ("2024-01-03", 90.9), ("2024-01-04", 91.0)])
    loader = PriceLoader(cache_dir=tmp_path, offline=True)
    rets = loader.load_returns(["SPY", "AGG"])
    # Two return rows (pct_change drops the first)
    assert len(rets) == 2
    assert list(rets.columns) == ["SPY", "AGG"]
    assert rets["SPY"].iloc[0] == pytest.approx(0.01)


def test_refresh_writes_cache_from_yfinance(tmp_path, monkeypatch):
    fake_df = pd.DataFrame(
        {"Adj Close": [470.1, 471.5]},
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="Date"),
    )
    import yfinance as yf
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: fake_df.copy())
    loader = PriceLoader(cache_dir=tmp_path, offline=False)
    loader.refresh(["SPY"])
    cached = tmp_path / "SPY.csv"
    assert cached.exists()
    df = pd.read_csv(cached)
    assert list(df.columns) == ["date", "adj_close"]


def test_refresh_raises_on_yfinance_empty(tmp_path, monkeypatch):
    import yfinance as yf
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: pd.DataFrame())
    loader = PriceLoader(cache_dir=tmp_path, offline=False)
    with pytest.raises(DataError, match="no rows"):
        loader.refresh(["BAD"])


# ---------------------------------------------------------------------------
# Fama-French parser
# ---------------------------------------------------------------------------


def _make_ff_zip(content: str) -> bytes:
    """Pack ``content`` into a ZIP under a CSV name."""
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w") as zf:
        zf.writestr("F-F_Research_Data_Factors_daily.csv", content)
    return bio.getvalue()


FF_FIXTURE_TEXT = """This file was created by Tuck and is freely available.
The factors are constructed using ...

,Mkt-RF,SMB,HML,RF
20240102,0.50,0.10,-0.20,0.020
20240103,-0.30,0.15,0.05,0.020
20240104,0.10,-0.05,0.10,0.020

  Annual Factors: January-December

196307,8.43,3.04,-2.30,0.27
"""


def test_fetch_fama_french_parses_daily_section(tmp_path, monkeypatch):
    session = Mock()
    session.get.return_value = Mock(status_code=200, content=_make_ff_zip(FF_FIXTURE_TEXT))
    df = fetch_fama_french_daily(cache_dir=tmp_path, session=session)
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert len(df) == 3  # 3 daily rows in fixture; monthly footer ignored
    # Values are divided by 100
    assert df["Mkt-RF"].iloc[0] == pytest.approx(0.005)
    assert df["RF"].iloc[0] == pytest.approx(0.0002)
    # Cache was written
    assert (tmp_path / "fama_french_daily.csv").exists()


def test_fetch_fama_french_uses_cache_on_second_call(tmp_path):
    """First call (mocked) writes cache; second call (no session) reads cache."""
    session = Mock()
    session.get.return_value = Mock(status_code=200, content=_make_ff_zip(FF_FIXTURE_TEXT))
    df1 = fetch_fama_french_daily(cache_dir=tmp_path, session=session)
    # Second call: no session provided AND cache exists → reads cache, no HTTP
    df2 = fetch_fama_french_daily(cache_dir=tmp_path)
    pd.testing.assert_frame_equal(df1, df2)


def test_fetch_fama_french_raises_on_http_error(tmp_path):
    session = Mock()
    session.get.return_value = Mock(status_code=404)
    with pytest.raises(FactorError, match="404"):
        fetch_fama_french_daily(cache_dir=tmp_path, session=session)


def test_fetch_fama_french_raises_on_missing_csv_in_zip(tmp_path):
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w") as zf:
        zf.writestr("README.txt", "no csv here")
    session = Mock()
    session.get.return_value = Mock(status_code=200, content=bio.getvalue())
    with pytest.raises(FactorError, match="No CSV"):
        fetch_fama_french_daily(cache_dir=tmp_path, session=session)


def test_fetch_fama_french_raises_when_header_missing(tmp_path):
    bad_text = "no header anywhere in this file\nblah blah\n"
    session = Mock()
    session.get.return_value = Mock(status_code=200, content=_make_ff_zip(bad_text))
    with pytest.raises(FactorError, match="header"):
        fetch_fama_french_daily(cache_dir=tmp_path, session=session)


def test_load_fama_french_offline(tmp_path):
    # Pre-seed cache
    pd.DataFrame(
        {"Mkt-RF": [0.005, -0.003], "SMB": [0.001, 0.0015],
         "HML": [-0.002, 0.0005], "RF": [0.0002, 0.0002]},
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
    ).to_csv(tmp_path / "fama_french_daily.csv", index_label="date")
    df = load_fama_french(cache_dir=tmp_path, offline=True)
    assert len(df) == 2
    assert df["Mkt-RF"].iloc[0] == 0.005


def test_load_fama_french_offline_raises_when_cache_missing(tmp_path):
    with pytest.raises(FactorError, match="Offline mode"):
        load_fama_french(cache_dir=tmp_path, offline=True)


def test_load_fama_french_clips_to_window(tmp_path):
    pd.DataFrame(
        {"Mkt-RF": [0.001, 0.002, 0.003, 0.004], "SMB": [0]*4,
         "HML": [0]*4, "RF": [0.0002]*4},
        index=pd.to_datetime(["2024-01-02", "2024-02-15", "2024-06-01", "2024-09-30"]),
    ).to_csv(tmp_path / "fama_french_daily.csv", index_label="date")
    df = load_fama_french(cache_dir=tmp_path, offline=True,
                          start="2024-02-01", end="2024-06-30")
    assert len(df) == 2  # Feb-15 and Jun-01

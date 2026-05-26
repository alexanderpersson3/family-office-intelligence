"""Price data loader — yfinance fetch + on-disk CSV cache.

Same shape as Repo #2's PriceLoader (kept intentionally similar for
portfolio consistency). Online mode hits yfinance and caches; offline
mode reads CSV only and refuses network. The bundled cache in
``data/sample/`` enables the demo to run without internet.

Cache format: one CSV per ticker, columns ``date,adj_close``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

YFINANCE_THROTTLE_S = 0.1


class DataError(RuntimeError):
    """Anything that goes wrong loading or caching price data."""


class PriceLoader:
    """Adjusted-close loader with deterministic on-disk cache.

    Parameters
    ----------
    cache_dir : Path
        Where ``{ticker}.csv`` files live. Created on first write if needed.
    offline : bool
        If True, never touch the network — read only from cache.
    """

    def __init__(self, cache_dir: Path, offline: bool = False):
        self.cache_dir = Path(cache_dir)
        self.offline = offline
        if not offline:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, ticker: str) -> Path:
        return self.cache_dir / f"{ticker}.csv"

    def _read_cache(self, ticker: str) -> pd.Series:
        path = self._cache_path(ticker)
        if not path.exists():
            raise DataError(f"No cached prices for {ticker!r} at {path}")
        df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
        if "adj_close" not in df.columns:
            raise DataError(f"Cache file {path} missing 'adj_close' column")
        series = df["adj_close"].astype(float)
        series.name = ticker
        return series

    def _write_cache(self, ticker: str, series: pd.Series) -> None:
        path = self._cache_path(ticker)
        df = series.rename("adj_close").to_frame()
        df.index.name = "date"
        df.to_csv(path)
        logger.debug("Wrote %d rows for %s to %s", len(df), ticker, path)

    def load(
        self,
        ticker: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.Series:
        """Return the adjusted-close series for ``ticker``, clipped to window."""
        if self.offline:
            series = self._read_cache(ticker)
        else:
            try:
                series = self._read_cache(ticker)
            except DataError:
                self.refresh([ticker])
                series = self._read_cache(ticker)

        if start is not None:
            series = series[series.index >= pd.to_datetime(start)]
        if end is not None:
            series = series[series.index <= pd.to_datetime(end)]
        return series

    def load_returns(
        self,
        tickers: List[str],
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Return a DataFrame of daily simple returns, columns=tickers,
        index=date. Aligns on intersection of trading days."""
        cols = []
        for t in tickers:
            cols.append(self.load(t, start=start, end=end).pct_change())
        df = pd.concat(cols, axis=1).dropna()
        df.columns = tickers
        return df

    def refresh(self, tickers: List[str], start: str = "2019-01-01") -> None:
        """Pull fresh data from yfinance and overwrite the cache."""
        if self.offline:
            raise DataError("refresh() called in offline mode — cannot fetch data")

        import yfinance as yf  # noqa: WPS433

        for i, ticker in enumerate(tickers):
            if i > 0:
                time.sleep(YFINANCE_THROTTLE_S)
            logger.info("Fetching %s from yfinance (start=%s)", ticker, start)
            data = yf.download(
                ticker, start=start, progress=False, auto_adjust=False, threads=False,
            )
            if data.empty:
                raise DataError(f"yfinance returned no rows for {ticker!r}")
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            if "Adj Close" not in data.columns:
                raise DataError(
                    f"yfinance response for {ticker!r} lacks 'Adj Close' "
                    f"(got {list(data.columns)})"
                )
            series = data["Adj Close"].dropna()
            series.name = ticker
            self._write_cache(ticker, series)

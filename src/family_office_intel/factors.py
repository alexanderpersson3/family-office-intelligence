"""Fama-French factor data loader.

Source: Kenneth French's data library at Dartmouth Tuck —
https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html

Downloads the daily F-F 3-factor ZIP, extracts the CSV, parses the daily
section (the file also has a monthly section at the bottom). Caches the
parsed CSV locally; the demo bundles a frozen snapshot.

The factors are returned in *decimal* form (not percent), aligned to a
DatetimeIndex of business days:

    Mkt-RF   — market excess return over risk-free
    SMB      — small-minus-big size factor
    HML      — high-minus-low value factor
    RF       — risk-free rate

These can be regressed against portfolio excess returns to decompose
exposures.
"""

from __future__ import annotations

import io
import logging
import os
import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)


FF_DAILY_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)
DEFAULT_TIMEOUT_S = 30


class FactorError(RuntimeError):
    """Anything that goes wrong loading factor data."""


def _polite_ua() -> str:
    return os.environ.get(
        "KEN_FRENCH_USER_AGENT",
        "family-office-intelligence/0.1 (research)",
    )


def fetch_fama_french_daily(
    cache_dir: Optional[Path] = None,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Download Fama-French 3-factor daily CSV and parse it.

    Returns a DataFrame indexed by date with columns
    ``['Mkt-RF', 'SMB', 'HML', 'RF']`` in *decimal* form.

    If ``cache_dir`` is given and contains ``fama_french_daily.csv``,
    reads from there instead. After a successful download, writes the
    parsed result to ``cache_dir/fama_french_daily.csv`` for next time.
    """
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cached_path = cache_dir / "fama_french_daily.csv"
        if cached_path.exists():
            df = pd.read_csv(cached_path, parse_dates=["date"]).set_index("date")
            return df

    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": _polite_ua()})

    resp = session.get(FF_DAILY_URL, timeout=DEFAULT_TIMEOUT_S)
    if resp.status_code != 200:
        raise FactorError(
            f"Ken French daily ZIP returned HTTP {resp.status_code}"
        )

    df = _parse_ff_daily_zip(resp.content)

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_dir / "fama_french_daily.csv", index_label="date")

    return df


def _parse_ff_daily_zip(zip_bytes: bytes) -> pd.DataFrame:
    """Parse the F-F daily 3-factor CSV out of the downloaded ZIP.

    The file format:
      - A short header block with copyright text
      - Then the daily series (date in YYYYMMDD format) with columns
        Mkt-RF, SMB, HML, RF — values are in PERCENT
      - A trailing copyright footer

    We find the data block by detecting the header row (starts with a
    blank cell or just the column names without a date) and parse from
    there until the trailing footer or end of file.
    """
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        # ZIP usually contains a single CSV named exactly like the URL
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise FactorError(f"No CSV in F-F ZIP (got: {zf.namelist()})")
        csv_bytes = zf.read(names[0])

    text = csv_bytes.decode("latin-1")
    # Find the header line "Mkt-RF, SMB, HML, RF" (with leading whitespace
    # and a comma before — the date column is unnamed in the source file)
    lines = text.splitlines()
    header_idx = None
    for i, line in enumerate(lines):
        # Header row has all four factor names; tolerate whitespace
        parts = [p.strip() for p in line.split(",")]
        if parts[1:5] == ["Mkt-RF", "SMB", "HML", "RF"]:
            header_idx = i
            break
    if header_idx is None:
        raise FactorError("Could not locate F-F header row in CSV")

    # Data rows start after header_idx; stop at the first non-numeric date
    rows = []
    for line in lines[header_idx + 1:]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        date_str = parts[0]
        # Daily data has 8-digit YYYYMMDD; monthly section has 6-digit YYYYMM
        if not date_str.isdigit() or len(date_str) != 8:
            # Reached end of daily section (start of monthly or footer)
            break
        try:
            date = pd.to_datetime(date_str, format="%Y%m%d")
            mkt_rf = float(parts[1]) / 100.0
            smb = float(parts[2]) / 100.0
            hml = float(parts[3]) / 100.0
            rf = float(parts[4]) / 100.0
        except ValueError:
            continue
        rows.append((date, mkt_rf, smb, hml, rf))

    if not rows:
        raise FactorError("Parsed F-F daily file but found no data rows")

    df = pd.DataFrame(rows, columns=["date", "Mkt-RF", "SMB", "HML", "RF"])
    df = df.set_index("date").sort_index()
    return df


def load_fama_french(
    cache_dir: Path,
    offline: bool = False,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """High-level convenience wrapper.

    In offline mode, reads from ``cache_dir/fama_french_daily.csv`` only.
    In online mode, downloads if cache missing, then reads.
    """
    cached = cache_dir / "fama_french_daily.csv"
    if offline:
        if not cached.exists():
            raise FactorError(f"Offline mode: no cached factors at {cached}")
        df = pd.read_csv(cached, parse_dates=["date"]).set_index("date")
    else:
        df = fetch_fama_french_daily(cache_dir=cache_dir)

    if start is not None:
        df = df[df.index >= pd.to_datetime(start)]
    if end is not None:
        df = df[df.index <= pd.to_datetime(end)]
    return df

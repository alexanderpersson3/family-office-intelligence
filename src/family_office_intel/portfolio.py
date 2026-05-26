"""Portfolio data structures.

A :class:`Holding` is one position in one instrument. A :class:`Portfolio`
is a named collection of holdings with weights summing to ~1.

Asset-class taxonomy is intentionally coarse (the MVP doesn't try to do
sector rotation or sub-asset attribution). The look-through layer in v2
will decompose ETFs into underlying single-name exposures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal

from pydantic import BaseModel, Field, field_validator

AssetClass = Literal["equity", "bond", "commodity", "cash", "alternative"]


class Holding(BaseModel):
    """One line item in a portfolio."""

    ticker: str = Field(..., min_length=1, description="Symbol, e.g. 'SPY' or 'CASH'")
    asset_class: AssetClass = Field(..., description="Coarse asset-class label")
    weight: float = Field(..., ge=0.0, le=1.0, description="Portfolio weight (0 to 1)")
    name: str = Field("", description="Human-readable name, e.g. 'SPDR S&P 500 ETF'")

    @field_validator("ticker")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()


class Portfolio(BaseModel):
    """A named collection of holdings."""

    name: str = Field(..., min_length=1)
    holdings: List[Holding] = Field(..., min_length=1)
    as_of: str = Field(..., description="ISO date this snapshot reflects")
    base_currency: str = Field("USD", description="ISO-4217 code")

    @property
    def total_weight(self) -> float:
        return sum(h.weight for h in self.holdings)

    def is_valid(self, tolerance: float = 1e-6) -> bool:
        return abs(self.total_weight - 1.0) <= tolerance

    def weights_by_asset_class(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for h in self.holdings:
            out[h.asset_class] = out.get(h.asset_class, 0.0) + h.weight
        return out

    def get(self, ticker: str) -> Holding:
        t = ticker.strip().upper()
        for h in self.holdings:
            if h.ticker == t:
                return h
        raise KeyError(f"No holding for ticker {t!r} in portfolio {self.name!r}")

    @property
    def tickers(self) -> list[str]:
        return [h.ticker for h in self.holdings]

    @property
    def tradeable_tickers(self) -> list[str]:
        """Tickers we actually expect to have price series for (excludes cash)."""
        return [h.ticker for h in self.holdings if h.asset_class != "cash"]


# ---------------------------------------------------------------------------
# Demo portfolio — used by tests and CLI default
# ---------------------------------------------------------------------------


def demo_portfolio(as_of: str = "2024-12-31") -> Portfolio:
    """A diversified 6-holding family-office-style portfolio for the demo.

    Weights chosen for a moderate growth profile:
      * 40% US large-cap (SPY) — core equity
      * 15% international developed (VEA) — diversifier
      * 10% emerging markets (IEMG) — growth tilt
      * 25% US aggregate bonds (AGG) — ballast
      * 7% gold (GLD) — inflation / regime hedge
      * 3% cash (CASH) — operational reserve
    Total 100%.
    """
    return Portfolio(
        name="Demo Diversified Growth",
        as_of=as_of,
        base_currency="USD",
        holdings=[
            Holding(ticker="SPY", asset_class="equity", weight=0.40,
                    name="SPDR S&P 500 ETF Trust"),
            Holding(ticker="VEA", asset_class="equity", weight=0.15,
                    name="Vanguard FTSE Developed Markets ETF"),
            Holding(ticker="IEMG", asset_class="equity", weight=0.10,
                    name="iShares Core MSCI Emerging Markets ETF"),
            Holding(ticker="AGG", asset_class="bond", weight=0.25,
                    name="iShares Core US Aggregate Bond ETF"),
            Holding(ticker="GLD", asset_class="commodity", weight=0.07,
                    name="SPDR Gold Shares"),
            Holding(ticker="CASH", asset_class="cash", weight=0.03,
                    name="USD cash"),
        ],
    )

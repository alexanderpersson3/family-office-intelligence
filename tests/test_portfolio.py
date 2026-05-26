"""Tests for the Portfolio data structures."""

from __future__ import annotations

import pytest

from family_office_intel.portfolio import Holding, Portfolio, demo_portfolio


def test_holding_uppercases_ticker():
    h = Holding(ticker="spy", asset_class="equity", weight=0.5)
    assert h.ticker == "SPY"


def test_holding_rejects_invalid_weight():
    with pytest.raises(Exception):
        Holding(ticker="SPY", asset_class="equity", weight=-0.1)
    with pytest.raises(Exception):
        Holding(ticker="SPY", asset_class="equity", weight=1.1)


def test_holding_rejects_invalid_asset_class():
    with pytest.raises(Exception):
        Holding(ticker="SPY", asset_class="nonsense", weight=0.5)


def test_portfolio_total_weight_and_validity():
    p = Portfolio(
        name="Test", as_of="2024-12-31",
        holdings=[
            Holding(ticker="SPY", asset_class="equity", weight=0.6),
            Holding(ticker="AGG", asset_class="bond", weight=0.4),
        ],
    )
    assert p.total_weight == pytest.approx(1.0)
    assert p.is_valid()


def test_portfolio_underweight_is_invalid():
    p = Portfolio(
        name="X", as_of="2024-12-31",
        holdings=[Holding(ticker="SPY", asset_class="equity", weight=0.5)],
    )
    assert not p.is_valid()


def test_portfolio_weights_by_asset_class():
    p = Portfolio(
        name="X", as_of="2024-12-31",
        holdings=[
            Holding(ticker="SPY", asset_class="equity", weight=0.3),
            Holding(ticker="VEA", asset_class="equity", weight=0.2),
            Holding(ticker="AGG", asset_class="bond", weight=0.4),
            Holding(ticker="CASH", asset_class="cash", weight=0.1),
        ],
    )
    weights = p.weights_by_asset_class()
    assert weights["equity"] == pytest.approx(0.5)
    assert weights["bond"] == pytest.approx(0.4)
    assert weights["cash"] == pytest.approx(0.1)


def test_portfolio_get_by_ticker():
    p = demo_portfolio()
    h = p.get("spy")  # case-insensitive
    assert h.ticker == "SPY"
    with pytest.raises(KeyError, match="XYZ"):
        p.get("XYZ")


def test_portfolio_tradeable_tickers_excludes_cash():
    p = demo_portfolio()
    assert "CASH" in p.tickers
    assert "CASH" not in p.tradeable_tickers
    assert "SPY" in p.tradeable_tickers


def test_demo_portfolio_sums_to_one():
    p = demo_portfolio()
    assert p.is_valid()


def test_demo_portfolio_has_six_holdings():
    p = demo_portfolio()
    assert len(p.holdings) == 6


def test_portfolio_round_trips_through_json():
    p = demo_portfolio()
    restored = Portfolio.model_validate_json(p.model_dump_json())
    assert restored == p


def test_portfolio_empty_holdings_rejected():
    with pytest.raises(Exception):
        Portfolio(name="Empty", as_of="2024-12-31", holdings=[])

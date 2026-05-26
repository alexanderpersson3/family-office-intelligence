"""Tests for analysis + memo + CLI smoke."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from family_office_intel.analysis import (
    DEFAULT_SCENARIOS,
    ConcentrationStats,
    FactorRegression,
    FactorShock,
    apply_scenario,
    compute_concentration,
    compute_portfolio_returns,
    regress_on_fama_french,
)
from family_office_intel.cli import main
from family_office_intel.memo import render_portfolio_memo
from family_office_intel.portfolio import Holding, Portfolio, demo_portfolio


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _toy_returns(n: int = 252, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a (asset_returns_df, factors_df) pair with synthetic data."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    # Factor returns: Mkt-RF ~0.03%/day with 1% σ; SMB/HML small
    mkt = rng.normal(0.0003, 0.01, n)
    smb = rng.normal(0.0001, 0.005, n)
    hml = rng.normal(0.0, 0.005, n)
    rf = np.full(n, 0.0001)
    factors = pd.DataFrame({"Mkt-RF": mkt, "SMB": smb, "HML": hml, "RF": rf}, index=idx)

    # Asset returns: SPY ≈ 1x Mkt + noise; AGG ≈ 0.1x Mkt + noise
    eps_spy = rng.normal(0, 0.002, n)
    eps_agg = rng.normal(0, 0.001, n)
    spy = factors["Mkt-RF"].values + rf + eps_spy
    agg = 0.1 * factors["Mkt-RF"].values + rf + eps_agg
    cash = np.zeros(n)
    asset_rets = pd.DataFrame({"SPY": spy, "AGG": agg, "CASH": cash}, index=idx)
    return asset_rets, factors


def _toy_portfolio() -> Portfolio:
    return Portfolio(
        name="Toy 60/40", as_of="2024-12-31",
        holdings=[
            Holding(ticker="SPY", asset_class="equity", weight=0.6),
            Holding(ticker="AGG", asset_class="bond", weight=0.4),
        ],
    )


# ---------------------------------------------------------------------------
# Portfolio returns
# ---------------------------------------------------------------------------


def test_portfolio_returns_weighted_sum():
    p = _toy_portfolio()
    rets = pd.DataFrame(
        {"SPY": [0.01, 0.02], "AGG": [0.005, 0.003]},
        index=pd.bdate_range("2024-01-01", periods=2),
    )
    port = compute_portfolio_returns(p, rets)
    # Day 0: 0.6*0.01 + 0.4*0.005 = 0.008
    assert port.iloc[0] == pytest.approx(0.008)
    # Day 1: 0.6*0.02 + 0.4*0.003 = 0.0132
    assert port.iloc[1] == pytest.approx(0.0132)


def test_portfolio_returns_excludes_cash():
    """Cash holdings contribute zero — the function should NOT require a
    CASH return column."""
    p = demo_portfolio()
    rets = pd.DataFrame(
        {t: [0.01, 0.01] for t in p.tradeable_tickers},
        index=pd.bdate_range("2024-01-01", periods=2),
    )
    port = compute_portfolio_returns(p, rets)
    # Sum of tradeable weights = 1 - 0.03 (cash) = 0.97
    # All assets returned 0.01 → portfolio return = 0.01 * 0.97 = 0.0097
    assert port.iloc[0] == pytest.approx(0.0097)


def test_portfolio_returns_raises_on_missing_ticker():
    p = _toy_portfolio()
    rets = pd.DataFrame({"SPY": [0.01]}, index=pd.bdate_range("2024-01-01", periods=1))
    with pytest.raises(ValueError, match="missing required tickers"):
        compute_portfolio_returns(p, rets)


# ---------------------------------------------------------------------------
# Factor regression
# ---------------------------------------------------------------------------


def test_regress_recovers_known_factor_loading():
    """Asset SPY was constructed as 1x Mkt-RF + noise. A 100% SPY portfolio
    should regress to β_mkt ≈ 1.0."""
    asset_rets, factors = _toy_returns(n=500, seed=42)
    p = Portfolio(
        name="100% SPY", as_of="2024-12-31",
        holdings=[Holding(ticker="SPY", asset_class="equity", weight=1.0)],
    )
    port = compute_portfolio_returns(p, asset_rets)
    reg = regress_on_fama_french(port, factors, portfolio_name="SPY")
    assert reg.betas["Mkt-RF"] == pytest.approx(1.0, abs=0.05)
    # No real alpha — should be near zero
    assert abs(reg.alpha_daily) < 0.001


def test_regress_60_40_blend_lower_market_beta():
    """A 60/40 SPY/AGG blend should have market beta < 1 (since AGG is
    less market-correlated). AGG was constructed as 0.1x Mkt, so the
    blended beta is roughly 0.6*1 + 0.4*0.1 = 0.64."""
    asset_rets, factors = _toy_returns(n=500, seed=42)
    p = _toy_portfolio()
    port = compute_portfolio_returns(p, asset_rets)
    reg = regress_on_fama_french(port, factors, portfolio_name="60/40")
    assert 0.5 < reg.betas["Mkt-RF"] < 0.8


def test_regress_raises_on_missing_factor_column():
    rets = pd.Series([0.01] * 50,
                     index=pd.bdate_range("2024-01-01", periods=50))
    factors = pd.DataFrame({"Mkt-RF": [0.001]*50},  # missing SMB, HML, RF
                            index=pd.bdate_range("2024-01-01", periods=50))
    with pytest.raises(ValueError, match="missing columns"):
        regress_on_fama_french(rets, factors)


def test_regress_raises_on_too_few_observations():
    asset_rets, factors = _toy_returns(n=20, seed=0)
    p = _toy_portfolio()
    port = compute_portfolio_returns(p, asset_rets)
    with pytest.raises(ValueError, match="at least 30"):
        regress_on_fama_french(port, factors)


def test_regression_annualized_alpha_property():
    r = FactorRegression(
        portfolio_name="X", alpha_daily=0.0001, alpha_t_stat=2.0,
        betas={"Mkt-RF": 1.0, "SMB": 0, "HML": 0},
        beta_t_stats={"Mkt-RF": 10, "SMB": 0, "HML": 0},
        r_squared=0.95, n_observations=500,
    )
    assert r.annualized_alpha == pytest.approx(0.0001 * 252)
    assert r.annualized_alpha_pct == pytest.approx(0.0001 * 252 * 100)


# ---------------------------------------------------------------------------
# Concentration
# ---------------------------------------------------------------------------


def test_concentration_hhi_for_equal_weights():
    p = Portfolio(
        name="Equal-weighted 4", as_of="2024-12-31",
        holdings=[
            Holding(ticker="A", asset_class="equity", weight=0.25),
            Holding(ticker="B", asset_class="equity", weight=0.25),
            Holding(ticker="C", asset_class="bond", weight=0.25),
            Holding(ticker="D", asset_class="bond", weight=0.25),
        ],
    )
    c = compute_concentration(p)
    assert c.hhi == pytest.approx(0.25)         # 4 * 0.25² = 0.25
    assert c.effective_n == pytest.approx(4.0)


def test_concentration_hhi_for_one_holding():
    p = Portfolio(
        name="100% SPY", as_of="2024-12-31",
        holdings=[Holding(ticker="SPY", asset_class="equity", weight=1.0)],
    )
    c = compute_concentration(p)
    assert c.hhi == 1.0
    assert c.effective_n == 1.0


def test_concentration_for_demo_portfolio_is_moderate():
    p = demo_portfolio()
    c = compute_concentration(p)
    # 6 holdings with max 40%; HHI well below 0.5 (high), well above 1/6=0.167 (equal)
    assert 0.20 < c.hhi < 0.40
    assert 2.5 < c.effective_n < 5.0


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


def _toy_regression(mkt_beta=0.6) -> FactorRegression:
    return FactorRegression(
        portfolio_name="X", alpha_daily=0, alpha_t_stat=0,
        betas={"Mkt-RF": mkt_beta, "SMB": 0.1, "HML": -0.05},
        beta_t_stats={"Mkt-RF": 5, "SMB": 2, "HML": -1},
        r_squared=0.8, n_observations=500,
    )


def test_apply_scenario_computes_linear_pnl():
    reg = _toy_regression(mkt_beta=0.6)
    shock = FactorShock(name="m20", description="market -20%",
                        shocks={"Mkt-RF": -0.20})
    res = apply_scenario(reg, shock)
    # P&L = 0.6 * -0.20 = -0.12 → -12%
    assert res.estimated_pnl_pct == pytest.approx(-12.0)


def test_apply_scenario_combines_multiple_factors():
    reg = _toy_regression(mkt_beta=0.6)
    shock = FactorShock(name="combo", description="",
                        shocks={"Mkt-RF": 0.10, "SMB": 0.05, "HML": -0.05})
    # 0.6*0.10 + 0.1*0.05 + (-0.05)*(-0.05) = 0.06 + 0.005 + 0.0025 = 0.0675 → 6.75%
    res = apply_scenario(reg, shock)
    assert res.estimated_pnl_pct == pytest.approx(6.75)


def test_apply_scenario_rejects_unknown_factor():
    reg = _toy_regression()
    shock = FactorShock(name="bad", description="",
                        shocks={"RMW": 0.05})  # not in regression
    with pytest.raises(ValueError, match="not in regression"):
        apply_scenario(reg, shock)


def test_default_scenarios_cover_drawdown_and_rally():
    names = {s.name for s in DEFAULT_SCENARIOS}
    assert any("drawdown" in n for n in names)
    assert any("rally" in n for n in names)


# ---------------------------------------------------------------------------
# Memo rendering
# ---------------------------------------------------------------------------


def test_render_portfolio_memo_has_required_sections():
    p = demo_portfolio()
    reg = _toy_regression()
    c = compute_concentration(p)
    scens = [apply_scenario(reg, s) for s in DEFAULT_SCENARIOS]
    memo = render_portfolio_memo(p, reg, c, scens)
    assert "# Portfolio Review" in memo
    assert "## Allocation" in memo
    assert "## Concentration" in memo
    assert "## Factor exposure" in memo
    assert "## Scenario analysis" in memo
    assert "## Limitations of this read" in memo


def test_render_portfolio_memo_includes_all_tickers():
    p = demo_portfolio()
    reg = _toy_regression()
    c = compute_concentration(p)
    memo = render_portfolio_memo(p, reg, c, [])
    for h in p.holdings:
        assert h.ticker in memo


def test_render_portfolio_memo_lists_worst_and_best_scenarios():
    p = demo_portfolio()
    reg = _toy_regression()
    c = compute_concentration(p)
    scens = [apply_scenario(reg, s) for s in DEFAULT_SCENARIOS]
    memo = render_portfolio_memo(p, reg, c, scens)
    assert "Worst case" in memo
    assert "Best case" in memo


# ---------------------------------------------------------------------------
# CLI smoke
# ---------------------------------------------------------------------------


def test_cli_version():
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.output


def test_cli_report_runs_on_bundled_cache(tmp_path):
    runner = CliRunner()
    out = tmp_path / "memo.md"
    result = runner.invoke(main, [
        "report", "--output", str(out),
        "--start", "2022-01-01", "--end", "2024-12-31",
    ])
    assert result.exit_code == 0, result.output
    assert out.exists()
    content = out.read_text()
    assert "Portfolio Review" in content
    assert "SPY" in content


def test_cli_report_to_stdout_when_no_output():
    runner = CliRunner()
    result = runner.invoke(main, [
        "report",
        "--start", "2022-01-01", "--end", "2024-12-31",
    ])
    assert result.exit_code == 0, result.output
    assert "# Portfolio Review" in result.output

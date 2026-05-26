"""Factor regression + concentration + scenario analysis.

Three small layers, all deterministic, no LLM, no network.

* :func:`regress_on_fama_french` — OLS of portfolio excess returns on the
  Fama-French 3 factors. Returns alpha, factor betas, t-stats, R².
* :func:`compute_concentration` — weights-by-class, Herfindahl-Hirschman
  Index, effective number of holdings.
* :func:`apply_scenario` — given a factor regression, estimate portfolio
  P&L under a hypothetical shock.

The math is intentionally textbook (Fama-French 1993, Brinson-Hood-Beebower
1986); the value is the discipline + the auto-rendered memo, not novel
methodology.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .portfolio import Portfolio

FACTOR_NAMES = ["Mkt-RF", "SMB", "HML"]
TRADING_DAYS_PER_YEAR = 252


# ---------------------------------------------------------------------------
# Portfolio returns
# ---------------------------------------------------------------------------


def compute_portfolio_returns(
    portfolio: Portfolio,
    asset_returns: pd.DataFrame,
) -> pd.Series:
    """Daily portfolio return = Σ weight_i × return_i for tradeable holdings.

    Cash holdings contribute zero return (we don't model accrued interest
    in the MVP). Asset returns must be a DataFrame indexed by date with
    one column per ticker that appears in ``portfolio.tradeable_tickers``.

    Raises if a tradeable ticker has no return column.
    """
    missing = [t for t in portfolio.tradeable_tickers if t not in asset_returns.columns]
    if missing:
        raise ValueError(
            f"asset_returns missing required tickers: {missing}"
        )
    weight_series = pd.Series(
        {h.ticker: h.weight for h in portfolio.holdings if h.asset_class != "cash"}
    )
    # Align order
    weight_series = weight_series.reindex(portfolio.tradeable_tickers)
    rets = asset_returns[portfolio.tradeable_tickers]
    return (rets * weight_series).sum(axis=1).rename("portfolio_return")


# ---------------------------------------------------------------------------
# Factor regression
# ---------------------------------------------------------------------------


@dataclass
class FactorRegression:
    """OLS regression of portfolio excess returns on Fama-French factors."""

    portfolio_name: str
    alpha_daily: float
    alpha_t_stat: float
    betas: Dict[str, float]
    beta_t_stats: Dict[str, float]
    r_squared: float
    n_observations: int

    @property
    def annualized_alpha(self) -> float:
        return self.alpha_daily * TRADING_DAYS_PER_YEAR

    @property
    def annualized_alpha_pct(self) -> float:
        return self.annualized_alpha * 100

    @property
    def factor_names(self) -> list[str]:
        return list(self.betas.keys())


def regress_on_fama_french(
    portfolio_returns: pd.Series,
    factors: pd.DataFrame,
    portfolio_name: str = "Portfolio",
) -> FactorRegression:
    """Regress (portfolio_return − RF) on (Mkt-RF, SMB, HML) + intercept.

    Aligns on intersection of dates. Requires at least 30 overlapping
    days; raises ValueError otherwise.
    """
    required = FACTOR_NAMES + ["RF"]
    missing = [c for c in required if c not in factors.columns]
    if missing:
        raise ValueError(f"factors DataFrame missing columns: {missing}")

    df = pd.concat(
        [portfolio_returns.rename("port"), factors[required]],
        axis=1,
    ).dropna()
    n = len(df)
    if n < 30:
        raise ValueError(f"Need at least 30 overlapping observations; got {n}")

    y = df["port"] - df["RF"]
    X = sm.add_constant(df[FACTOR_NAMES])
    model = sm.OLS(y, X).fit()

    return FactorRegression(
        portfolio_name=portfolio_name,
        alpha_daily=float(model.params["const"]),
        alpha_t_stat=float(model.tvalues["const"]),
        betas={f: float(model.params[f]) for f in FACTOR_NAMES},
        beta_t_stats={f: float(model.tvalues[f]) for f in FACTOR_NAMES},
        r_squared=float(model.rsquared),
        n_observations=n,
    )


# ---------------------------------------------------------------------------
# Concentration
# ---------------------------------------------------------------------------


@dataclass
class ConcentrationStats:
    by_asset_class: Dict[str, float]
    by_ticker: Dict[str, float]
    hhi: float                # Σ w_i² — 0 (perfectly diversified) → 1 (fully concentrated)
    effective_n: float        # 1 / HHI — "as if" equally weighted in this many


def compute_concentration(portfolio: Portfolio) -> ConcentrationStats:
    by_ticker = {h.ticker: h.weight for h in portfolio.holdings}
    hhi = sum(w ** 2 for w in by_ticker.values())
    effective_n = 1.0 / hhi if hhi > 0 else 0.0
    return ConcentrationStats(
        by_asset_class=portfolio.weights_by_asset_class(),
        by_ticker=by_ticker,
        hhi=hhi,
        effective_n=effective_n,
    )


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


@dataclass
class FactorShock:
    """A hypothetical move in factor returns over a single horizon."""

    name: str
    description: str
    shocks: Dict[str, float] = field(default_factory=dict)


@dataclass
class ScenarioResult:
    scenario: FactorShock
    estimated_pnl_pct: float       # portfolio % return under the shock


def apply_scenario(
    regression: FactorRegression,
    shock: FactorShock,
) -> ScenarioResult:
    """Estimate portfolio P&L under a hypothetical factor shock.

    P&L = Σ β_k × shock_k. Ignores α (a single-horizon shock isn't
    drift) and the residual variance. Conservative interpretation.
    """
    unknown = set(shock.shocks) - set(regression.betas)
    if unknown:
        raise ValueError(
            f"Shock references factors not in regression: {sorted(unknown)}"
        )
    pnl = sum(regression.betas[k] * v for k, v in shock.shocks.items())
    return ScenarioResult(scenario=shock, estimated_pnl_pct=pnl * 100)


DEFAULT_SCENARIOS: List[FactorShock] = [
    FactorShock(
        name="equity_drawdown_20pct",
        description="Broad equity market falls 20%, factor tilts neutral.",
        shocks={"Mkt-RF": -0.20, "SMB": 0.0, "HML": 0.0},
    ),
    FactorShock(
        name="value_rally_10pct",
        description="Value factor rallies 10% with equity market flat.",
        shocks={"Mkt-RF": 0.0, "SMB": 0.0, "HML": 0.10},
    ),
    FactorShock(
        name="small_cap_surge_10pct",
        description="Small caps outperform by 10% with equity market flat.",
        shocks={"Mkt-RF": 0.0, "SMB": 0.10, "HML": 0.0},
    ),
    FactorShock(
        name="rate_shock_risk_off",
        description="Risk-off proxy: equities -5%, small caps lag (-3% SMB), value bid (+2% HML).",
        shocks={"Mkt-RF": -0.05, "SMB": -0.03, "HML": 0.02},
    ),
    FactorShock(
        name="goldilocks_rally",
        description="Soft-landing tape: equities +10%, small caps lead (+4% SMB), growth lead (-2% HML).",
        shocks={"Mkt-RF": 0.10, "SMB": 0.04, "HML": -0.02},
    ),
]

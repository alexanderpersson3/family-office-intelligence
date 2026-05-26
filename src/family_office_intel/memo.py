"""Render a CIO-style portfolio review as Markdown.

Pure presentation layer — takes the analysis layer's outputs and lays
them out in a memo a human CIO would read in 5 minutes.

Conventions:
* Allocations and concentration: tables.
* Factor regression: table with t-stats; commentary on the most
  significant loadings.
* Scenarios: ranked table of estimated portfolio P&L, with the worst
  and best called out in prose.
* Limitations: explicit section at the bottom; never hidden.
"""

from __future__ import annotations

from typing import List

from .analysis import (
    ConcentrationStats,
    FactorRegression,
    ScenarioResult,
)
from .portfolio import Portfolio


def render_portfolio_memo(
    portfolio: Portfolio,
    regression: FactorRegression,
    concentration: ConcentrationStats,
    scenarios: List[ScenarioResult],
    data_window: tuple[str, str] | None = None,
) -> str:
    lines: list[str] = []
    lines.append(f"# Portfolio Review — {portfolio.name}")
    lines.append("")
    lines.append(f"*As-of date: {portfolio.as_of}.  "
                 f"Base currency: {portfolio.base_currency}.  "
                 f"{len(portfolio.holdings)} holdings.*")
    if data_window:
        lines.append(f"*Analysis window: {data_window[0]} → {data_window[1]} "
                     f"({regression.n_observations} trading days).*")
    lines.append("")
    lines.append("---")
    lines.append("")

    # ----- Allocation -----
    lines.append("## Allocation")
    lines.append("")
    lines.append("| Ticker | Asset class | Weight | Description |")
    lines.append("|---|---|---:|---|")
    for h in portfolio.holdings:
        desc = h.name or ""
        lines.append(f"| {h.ticker} | {h.asset_class} | {h.weight * 100:.1f}% | {desc} |")
    lines.append(f"| **Total** | | **{portfolio.total_weight * 100:.1f}%** | |")
    lines.append("")

    # ----- Concentration -----
    lines.append("## Concentration")
    lines.append("")
    lines.append("**By asset class:**")
    lines.append("")
    lines.append("| Asset class | Weight |")
    lines.append("|---|---:|")
    for ac, w in sorted(concentration.by_asset_class.items(), key=lambda x: -x[1]):
        lines.append(f"| {ac} | {w * 100:.1f}% |")
    lines.append("")
    lines.append(f"**HHI: {concentration.hhi:.3f}** "
                 f"(effective number of holdings: {concentration.effective_n:.2f}).")
    lines.append("")
    lines.append(_concentration_commentary(concentration))
    lines.append("")

    # ----- Factor regression -----
    lines.append("## Factor exposure — Fama-French 3-factor regression")
    lines.append("")
    lines.append("Regression of portfolio excess returns (over RF) on Mkt-RF, SMB, HML.")
    lines.append("")
    lines.append("| Term | Estimate | t-statistic | Interpretation |")
    lines.append("|---|---:|---:|---|")
    lines.append(f"| α (daily) | {regression.alpha_daily * 1e4:+.2f} bps/day | {regression.alpha_t_stat:+.2f} | "
                 f"{_alpha_commentary(regression)} |")
    for f in regression.factor_names:
        beta = regression.betas[f]
        t = regression.beta_t_stats[f]
        lines.append(f"| β_{f} | {beta:+.3f} | {t:+.2f} | {_beta_commentary(f, beta)} |")
    lines.append("")
    lines.append(f"**Annualised α**: {regression.annualized_alpha_pct:+.2f}% / yr.  "
                 f"**R² = {regression.r_squared:.3f}** "
                 f"({regression.n_observations} daily observations).")
    lines.append("")

    # ----- Scenarios -----
    lines.append("## Scenario analysis")
    lines.append("")
    lines.append("Estimated portfolio P&L under hypothetical single-horizon factor shocks, "
                 "using the regression betas above. (P&L ignores α and residual variance — "
                 "conservative interpretation.)")
    lines.append("")
    lines.append("| Scenario | Mkt-RF | SMB | HML | Estimated P&L | Description |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for s in scenarios:
        sk = s.scenario.shocks
        sign_pnl = f"{s.estimated_pnl_pct:+.2f}%"
        lines.append(
            f"| {s.scenario.name} | {sk.get('Mkt-RF', 0)*100:+.1f}% | "
            f"{sk.get('SMB', 0)*100:+.1f}% | {sk.get('HML', 0)*100:+.1f}% | "
            f"**{sign_pnl}** | {s.scenario.description} |"
        )
    lines.append("")
    lines.append(_scenario_commentary(scenarios))
    lines.append("")

    # ----- Limitations -----
    lines.append("## Limitations of this read")
    lines.append("")
    lines.append("- **3-factor model only.** Mkt-RF + SMB + HML explains "
                 f"{regression.r_squared * 100:.1f}% of variance. The unexplained "
                 f"{(1 - regression.r_squared) * 100:.1f}% is style drift, asset-class effects "
                 "(bonds, gold), and idiosyncratic exposure not captured by these factors.")
    lines.append("- **Daily frequency.** Higher-frequency regimes (vol clustering, regime "
                 "breaks) are not modelled.")
    lines.append("- **Scenarios are linear in the betas.** Real drawdowns have non-linear "
                 "convexity (e.g., correlations rise in tails). Treat as first-order estimates.")
    lines.append("- **No look-through into ETF holdings.** SPY/VEA/IEMG are treated as "
                 "single-line exposures; underlying sector and single-name concentration is "
                 "not surfaced (v2 roadmap item).")
    lines.append("- **Cash earns zero in this MVP.** Real cash returns the RF rate; "
                 "for high-cash portfolios this understates returns.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("*Generated by family-office-intelligence. Data: Yahoo Finance "
                 "+ Kenneth French Data Library.*")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Commentary helpers
# ---------------------------------------------------------------------------


def _concentration_commentary(c: ConcentrationStats) -> str:
    if c.hhi > 0.5:
        return (f"Concentration is **high** (HHI {c.hhi:.2f}) — a single holding "
                "drives most of the risk. Equivalent to ~{:.1f} equally-weighted "
                "positions.").format(c.effective_n)
    if c.hhi > 0.25:
        return (f"Concentration is **moderate** (HHI {c.hhi:.2f}). "
                f"Equivalent to ~{c.effective_n:.1f} equally-weighted holdings.")
    return (f"Concentration is **diversified** (HHI {c.hhi:.2f}). "
            f"Equivalent to ~{c.effective_n:.1f} equally-weighted holdings.")


def _alpha_commentary(r: FactorRegression) -> str:
    if abs(r.alpha_t_stat) < 2:
        return "α is not statistically distinguishable from zero."
    if r.alpha_daily > 0:
        return "Statistically positive — outperforms FF-3 explained returns."
    return "Statistically negative — underperforms FF-3 explained returns."


def _beta_commentary(factor: str, beta: float) -> str:
    if factor == "Mkt-RF":
        if beta > 0.9:
            return "High market beta — broadly equity-like."
        elif beta > 0.5:
            return "Moderate market beta — diversified exposure."
        else:
            return "Low market beta — hedged or non-equity dominated."
    if factor == "SMB":
        if beta > 0.2:
            return "Small-cap tilt."
        elif beta < -0.2:
            return "Large-cap tilt."
        else:
            return "Size-neutral."
    if factor == "HML":
        if beta > 0.2:
            return "Value tilt."
        elif beta < -0.2:
            return "Growth tilt."
        else:
            return "Style-neutral."
    return ""


def _scenario_commentary(scenarios: List[ScenarioResult]) -> str:
    if not scenarios:
        return ""
    worst = min(scenarios, key=lambda s: s.estimated_pnl_pct)
    best = max(scenarios, key=lambda s: s.estimated_pnl_pct)
    return (f"**Worst case**: `{worst.scenario.name}` "
            f"({worst.estimated_pnl_pct:+.2f}%).  "
            f"**Best case**: `{best.scenario.name}` "
            f"({best.estimated_pnl_pct:+.2f}%).")

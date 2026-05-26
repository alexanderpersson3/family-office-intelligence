"""Command-line entry point for family-office-intelligence.

Usage::

    fointel report                           # demo portfolio, defaults
    fointel report --output memo.md          # write memo here
    fointel report --start 2023-01-01        # custom window
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import click

from . import __version__
from .analysis import (
    DEFAULT_SCENARIOS,
    apply_scenario,
    compute_concentration,
    compute_portfolio_returns,
    regress_on_fama_french,
)
from .data import PriceLoader
from .factors import load_fama_french
from .memo import render_portfolio_memo
from .portfolio import demo_portfolio


@click.group()
@click.version_option(__version__, prog_name="fointel")
def main():
    """Family-office portfolio intelligence."""


@main.command()
@click.option("--cache-dir", default="data/sample", show_default=True,
              type=click.Path(file_okay=False),
              help="Where bundled CSVs + Fama-French cache live")
@click.option("--start", default="2021-01-01", show_default=True,
              help="Analysis window start (inclusive)")
@click.option("--end", default="2024-12-31", show_default=True,
              help="Analysis window end (inclusive)")
@click.option("--output", "-o", default=None,
              type=click.Path(dir_okay=False),
              help="Write memo Markdown here (default: stdout)")
@click.option("--verbose", "-v", is_flag=True)
def report(cache_dir, start, end, output, verbose):
    """Run a full portfolio review and emit the CIO memo."""
    if verbose:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    cache = Path(cache_dir)
    if not cache.exists():
        click.echo(f"error: cache dir {cache} does not exist", err=True)
        sys.exit(2)

    # 1. Portfolio + concentration
    portfolio = demo_portfolio(as_of=end)
    if not portfolio.is_valid():
        click.echo(f"error: portfolio weights sum to {portfolio.total_weight:.4f}, "
                   "not 1.0", err=True)
        sys.exit(1)
    concentration = compute_concentration(portfolio)

    # 2. Price loader (offline mode — uses bundled cache)
    loader = PriceLoader(cache_dir=cache, offline=True)
    asset_returns = loader.load_returns(portfolio.tradeable_tickers,
                                         start=start, end=end)
    if verbose:
        click.echo(f"Loaded {len(asset_returns)} aligned daily returns for "
                   f"{len(asset_returns.columns)} tickers", err=True)

    # 3. Portfolio returns + factor regression
    factors = load_fama_french(cache_dir=cache, offline=True,
                                start=start, end=end)
    portfolio_returns = compute_portfolio_returns(portfolio, asset_returns)
    regression = regress_on_fama_french(
        portfolio_returns, factors, portfolio_name=portfolio.name,
    )
    if verbose:
        click.echo(f"Regression: α={regression.annualized_alpha_pct:+.2f}%/yr, "
                   f"R²={regression.r_squared:.3f}, n={regression.n_observations}",
                   err=True)

    # 4. Apply default scenarios
    scenarios = [apply_scenario(regression, s) for s in DEFAULT_SCENARIOS]

    # 5. Render memo
    memo = render_portfolio_memo(
        portfolio=portfolio,
        regression=regression,
        concentration=concentration,
        scenarios=scenarios,
        data_window=(start, end),
    )

    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(memo)
        click.echo(f"Wrote {output}", err=True)
    else:
        click.echo(memo)


if __name__ == "__main__":
    main()

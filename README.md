# Family Office Portfolio Intelligence

> Factor tilt, concentration, and scenario analysis on a portfolio,
> rendered as a CIO memo a human can defend in a room. Not yet another
> dashboard — a control system that surfaces what the holdings actually
> expose you to, with honest accounting of what the model can't see.

![License](https://img.shields.io/badge/code-MIT-green)
![Status](https://img.shields.io/badge/status-MVP-blue)
![Tests](https://img.shields.io/badge/tests-48%2F48%20passing-brightgreen)
![Data](https://img.shields.io/badge/data-Fama--French%20%2B%20yfinance-orange)

## Why this matters

Family offices and CIO functions need to *see through* their holdings:
what factors am I actually exposed to, where's the concentration, what
breaks in a rate shock. Passive reporting tells them what happened.
This binds the relative-value, credit, and memo components built earlier
into a steering layer that tells them what to do.

## Research basis

- **Fama & French (1993)** — the factor tradition; size/value as the
  lens for decomposing exposure. Their daily 3-factor series is the
  reference data feed this repo regresses against.
- **Brinson, Hood & Beebower (1986)** — performance attribution: how
  much return comes from allocation vs selection. (V2 work for this
  repo — the MVP does factor exposure, not Brinson-style attribution.)
- **Maillard, Roncalli & Teïletche (2010)** — equal-risk-contribution
  / risk parity for rebalancing discipline. (V2 — the rebalance layer.)
- **Master's theses to reverse-engineer (surfaced — read & vet next):**
  - Aalto, *Risk Premium Principal Components in factor risk parity
    portfolios* —
    [aaltodoc.aalto.fi](https://aaltodoc.aalto.fi/handle/123456789/107489)
  - KTH/DiVA, *Hierarchical Clustering in Risk-Based Portfolio
    Construction* —
    [diva-portal.org](https://www.diva-portal.org/smash/get/diva2:1609991/FULLTEXT01.pdf)

  *Math we're stealing:* equal-risk-contribution / risk-budgeting
  construction and PCA-based factor risk parity for the rebalance
  layer (v2).

- **Frontier to push beyond (2025–2026):** *Generative-AI Sector-Based
  Portfolio Construction* ([arXiv 2512.24526](https://arxiv.org/abs/2512.24526));
  *Portfolio-Optimization Benchmark for Evaluating LLMs* ([arXiv 2603.09301](https://arxiv.org/abs/2603.09301)).

**Hypothesis:** most family-office risk is hidden in look-through
exposures and correlated factor tilts; surfacing them with attribution
and scenario analysis changes allocation decisions more than picking
better managers.

## Data

| Source | Provides | Cost | License caveat |
|---|---|---|---|
| **Kenneth French Data Library** | Daily Fama-French 3 factors (Mkt-RF, SMB, HML, RF), 1926-07-01 → present | Free | Open. Polite User-Agent (set `KEN_FRENCH_USER_AGENT`). |
| **Yahoo Finance** via `yfinance==1.4.0` | ETF & equity adjusted close | Free | Yahoo TOS — personal/academic use. |
| FRED / ALFRED | Macro rates, custom scenarios | Free | Open *(roadmap.)* |
| SEC 13F filings | ETF look-through holdings | Free | Public *(roadmap.)* |

The MVP bundles ~1.5 MB of cached data in `data/sample/`:
- 5 ETF caches (SPY/VEA/IEMG/AGG/GLD), ~260 KB
- Full Fama-French daily 3-factor history, ~1.2 MB
This means the demo runs entirely offline.

## System design

```mermaid
flowchart LR
    A[Portfolio<br/>6 holdings + weights] --> B[Asset returns<br/>yfinance cache]
    A --> C[Concentration<br/>HHI + asset-class]
    B --> D[compute_portfolio_returns<br/>weighted sum, ex-cash]
    E[Fama-French daily<br/>Ken French cache] --> F[regress_on_fama_french<br/>OLS with intercept]
    D --> F
    F --> G[FactorRegression<br/>α, β_Mkt, β_SMB, β_HML, R²]
    G --> H[apply_scenario<br/>linear in betas]
    H --> I[ScenarioResult per shock]
    C --> J[render_portfolio_memo]
    G --> J
    I --> J
    J --> K[CIO memo markdown]
```

**Three disciplines do most of the work:**

1. **Cash contributes zero** to portfolio returns in the regression
   (we don't model accrued interest in the MVP). High-cash portfolios
   will see their α biased down by exactly the RF rate they're earning;
   v2 fixes this.

2. **Factor regression is OLS on excess returns over RF** (the textbook
   Fama-French setup). t-statistics are reported alongside every β so
   the memo can correctly flag "size-neutral" vs "small-cap tilt" by
   significance, not just point estimate.

3. **Scenarios are linear in the betas** (P&L = Σ β_k × shock_k). This
   is a known first-order approximation: tail correlations rise in
   actual drawdowns, so the linear estimate understates real losses
   under severe shocks. Named explicitly in the memo's Limitations
   section.

## Results

Run live against the demo portfolio (40% SPY / 15% VEA / 10% IEMG / 25%
AGG / 7% GLD / 3% cash) over 2022-01-01 → 2024-12-31:

```
fointel report --start 2022-01-01 --end 2024-12-31 -o memo.md
```

Bundled artifact: [`data/sample/portfolio_review_demo.md`](data/sample/portfolio_review_demo.md).

**Headline numbers:**

| Metric | Value | What it says |
|---|---:|---|
| β_Mkt-RF | **+0.603** (t=68.4) | Moderate equity beta. 65% equity allocation diluted by AGG (0.1× mkt) + GLD (zero) + cash. |
| β_SMB | -0.000 (t=-0.02) | **Size-neutral.** SPY/VEA/IEMG are all large-cap; no small-cap exposure. |
| β_HML | +0.022 (t=+2.19) | **Essentially style-neutral.** International ETFs lean modestly value; balanced by US growth weight. |
| α (annualised) | **-2.55%/yr** (t=-1.14) | Negative but **not statistically significant**. Drag is from bond + gold exposure that FF-3 doesn't price; not "underperformance" in any honest sense. |
| R² | **0.890** | FF-3 explains 89% of variance; the **unexplained 11% is exactly the bond + gold + cash exposure** outside the model. |

**Scenario analysis (all P&L is portfolio-level, linear in betas):**

| Scenario | Mkt | SMB | HML | Portfolio P&L |
|---|---:|---:|---:|---:|
| equity_drawdown_20pct | -20.0% | 0 | 0 | **-12.07%** |
| value_rally_10pct | 0 | 0 | +10.0% | +0.22% |
| small_cap_surge_10pct | 0 | +10.0% | 0 | -0.00% |
| rate_shock_risk_off | -5.0% | -3.0% | +2.0% | -2.97% |
| goldilocks_rally | +10.0% | +4.0% | -2.0% | +5.99% |

The portfolio's market beta of 0.60 means a 20% market drawdown
produces a -12% portfolio loss — the math a CIO does mentally before
sizing the equity weight in the first place. The near-zero SMB and HML
loadings mean style rotations barely affect this portfolio, which is
both feature (low style risk) and bug (no risk premium harvesting).

**Concentration:**

- HHI = 0.261, effective number of holdings ≈ 3.83
- Asset-class: 65% equity, 25% bond, 7% commodity, 3% cash
- Largest single line: 40% (SPY) — concentrated in the core position
  by design

## Risks & limitations

- **3-factor model only.** Mkt-RF + SMB + HML explains 89% of variance
  on this demo portfolio; the unexplained 11% is bond + gold + cash.
  A v2 with FF-5 (adding RMW, CMA) or bond-specific factors would
  account for the remainder. Until then, the regression β_Mkt
  systematically understates true equity sensitivity when the
  portfolio holds bonds (which also drift with Mkt-RF, just less).
- **Cash earns zero in the MVP.** Real cash returns the RF rate. For
  this 3%-cash portfolio the bias is negligible; for a 30%-cash
  portfolio it would systematically depress measured α by ~30% × RF.
- **No look-through into ETF holdings.** SPY is treated as a
  single-line equity exposure, not as 500 individual stocks. The
  sector/single-name concentration that lives *inside* SPY is
  invisible to this MVP. v2 roadmap item.
- **Scenarios are linear in β.** Real drawdowns have non-linear
  convexity (tail correlations rise, vol spikes, factor loadings
  themselves shift). Treat the scenario P&L as first-order estimates,
  not predictions.
- **Daily frequency, post-2022 window.** Higher-frequency regimes
  (vol clustering, regime breaks) are not modelled. The 2022-2024
  window is a specific macro regime (rate hikes + recovery); β's
  estimated here would shift under different macro conditions.
- **No private-asset modelling.** A real family office often has
  significant private equity, real estate, and direct holdings whose
  marks lag and whose factor exposures are opaque. v2 roadmap.
- **No tax awareness.** All allocations and rebalance suggestions are
  pre-tax. For taxable family offices this matters a lot. v2.

## What I'd build next for a real firm

1. **ETF look-through** — decompose SPY/VEA/IEMG into sector and
   single-name exposures (iShares / Vanguard publish holdings; SEC
   13F also a source). Surfaces the *real* concentration vs. the
   ETF-line concentration.
2. **FF-5 + bond factors** — adds RMW, CMA, term-spread, credit-spread
   so the regression actually explains bond and quality exposures.
   Targets R² > 0.97 on diversified portfolios.
3. **Brinson-style attribution** — decompose return into
   allocation vs. selection vs. interaction effects across a benchmark.
   The CIO-narrative question is "where did our active decisions
   help/hurt vs. a passive 60/40?" — this answers it.
4. **Tax-aware rebalancing** — accept a target weight set and current
   weights + tax-lot basis, output the lowest-tax-impact rebalance
   trades. Maximal portfolio-management value-add.
5. **Private-asset overlay** — illiquidity-discounted marks, lagged
   beta estimation, scenario stress with private-asset assumptions.
6. **Reuse the IC Memo Copilot** for manager-review memos with full
   source trails — the integration story that ties the portfolio's
   six repos together.

## Reproducibility

```bash
# install
python3.12 -m venv .venv && .venv/bin/pip install -e .

# polite Ken French User-Agent (optional for the bundled cache, required for refresh)
cp .env.example .env
# edit .env: KEN_FRENCH_USER_AGENT="your-project (Your Name email)"

# run the full report on the demo portfolio (offline, bundled data)
fointel report --start 2022-01-01 --end 2024-12-31 -o portfolio_review.md

# verbose mode: logs window, regression summary, etc.
fointel report --verbose

# tests
pytest                       # 48 hermetic tests, no network
```

To swap in your own portfolio: edit `demo_portfolio()` in
`src/family_office_intel/portfolio.py` to return your holdings (CLI
flag for arbitrary portfolio input is the next-iteration item).

---

*Built to the standards in [`PORTFOLIO_POLICY.md`](../PORTFOLIO_POLICY.md):
permissive code (MIT), public data first (Ken French + Yahoo), every
claim grounded in the regression output and the bundled memo artifact,
honest about what FF-3 can and can't explain.*

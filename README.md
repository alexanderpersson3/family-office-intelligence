# Family Office Portfolio Intelligence

> Factor tilt, look-through exposure, scenario analysis, and rebalance-cost-aware
> manager memos in one coherent workflow. A control system for a CIO — not yet
> another dashboard.

![License](https://img.shields.io/badge/code-MIT-green)
![Status](https://img.shields.io/badge/status-planned-lightgrey)

## Why this matters

Family offices and CIO functions need to *see through* their holdings: what
factors am I actually exposed to, where's the concentration, what breaks in a
rate shock, and what does rebalancing cost? Passive reporting tells them what
happened. This binds the relative-value, credit, and memo components built earlier
into a steering layer that tells them what to do.

## Research basis

- **Fama & French (1993)** — the factor tradition; size/value (and later
  momentum, quality) as the lens for decomposing exposure.
- **Brinson, Hood & Beebower (1986)** — performance attribution: how much return
  comes from allocation vs selection.
- **Maillard, Roncalli & Teïletche (2010)** — equal-risk-contribution / risk
  parity for rebalancing discipline.
- **Master's theses to reverse-engineer (surfaced — read & vet next):**
  - Aalto, *Risk Premium Principal Components in factor risk parity portfolios* —
    [aaltodoc.aalto.fi](https://aaltodoc.aalto.fi/handle/123456789/107489)
  - KTH/DiVA, *Hierarchical Clustering in Risk-Based Portfolio Construction* —
    [diva-portal.org](https://www.diva-portal.org/smash/get/diva2:1609991/FULLTEXT01.pdf)

  *Math we're stealing:* equal-risk-contribution / risk-budgeting construction and
  PCA-based factor risk parity for the look-through and rebalance layers.

- **Frontier to push beyond (2025–2026):** *Generative-AI Sector-Based Portfolio
  Construction* ([arXiv 2512.24526](https://arxiv.org/abs/2512.24526));
  *Portfolio-Optimization Benchmark for Evaluating LLMs*
  ([arXiv 2603.09301](https://arxiv.org/abs/2603.09301)). Target: LLM-assisted
  allocation that survives a turnover- and cost-aware benchmark.

**Hypothesis:** most family-office risk is hidden in look-through exposures and
correlated factor tilts; surfacing them with attribution and scenario analysis
changes allocation decisions more than picking better managers.

## Data

| Source | Provides | Cost | License caveat |
|---|---|---|---|
| Kenneth French Data Library | Factor returns | Free | Open |
| FRED / ALFRED | Macro, rates | Free | Open |
| Riksbanken / SCB | Nordic macro | Free | Open |
| SEC filings (13F etc.) | Holdings look-through | Free | Public |

## System design

```mermaid
flowchart LR
    A[Holdings + fund look-through] --> B[Factor decomposition]
    B --> C[Concentration + attribution]
    C --> D[Scenario / stress analysis]
    D --> E[Rebalance plan w/ cost awareness]
    E --> F[Manager / IC memo]
```

## Results

*(MVP target)* A factor-tilt + concentration + macro-sensitivity stack
benchmarked against passive reporting, with a rebalance proposal that accounts for
turnover cost and an auto-drafted CIO memo.

## Risks & limitations

Look-through data gaps · factor-model instability · scenario assumptions ·
rebalance-cost estimates · private-asset opacity. All documented.

## What I'd build next for a real firm

1. Private-asset modelling (illiquidity, lagged marks) alongside public look-through.
2. Tax-aware rebalancing.
3. Reuse of the IC Memo Copilot for manager-review memos with full source trails.

## Reproducibility

```bash
pip install -r requirements.txt
python -m family_office_intel.report --portfolio data/sample/portfolio.csv
pytest
```

---

*Built to the standards in [`PORTFOLIO_POLICY.md`](../PORTFOLIO_POLICY.md).*

"""family-office-intelligence — factor tilt, look-through, scenario, memos.

Public API:

    portfolio    — Holding + Portfolio data structures
    data         — yfinance price loader with CSV cache
    factors      — Fama-French factor loader (CSV + cached fixture)
    regression   — factor regression (OLS) + attribution                 [next turn]
    lookthrough  — ETF -> underlying exposure decomposition              [next turn]
    scenario     — apply factor shocks, compute portfolio impact         [next turn]
    memo         — CIO-style markdown renderer                           [next turn]
    cli          — fointel entry point                                   [next turn]

See README.md for scope and research basis.
"""

__version__ = "0.1.0"

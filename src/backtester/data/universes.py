"""Named ticker universes for cross-sectional strategies.

WARNING - survivorship bias:
    These lists are today's well-known large caps. Using them for a 2015
    backtest quietly assumes we knew in 2015 which companies would still be
    big in 2024 - companies that went bankrupt or were delisted are missing.
    That inflates backtest returns. A production system would use
    point-in-time index constituents. This limitation is documented in the
    README.
"""

from __future__ import annotations

UNIVERSES: dict[str, list[str]] = {
    "tech": [
        "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "ADBE", "CRM",
        "ORCL", "CSCO", "INTC", "AMD", "QCOM", "TXN", "IBM",
    ],
    "sectors": [  # SPDR sector ETFs: a much less survivorship-biased universe
        "XLK", "XLF", "XLV", "XLE", "XLY", "XLP", "XLI", "XLU", "XLB",
    ],
    "dow10": [
        "AAPL", "MSFT", "JPM", "JNJ", "PG", "KO", "HD", "UNH", "V", "DIS",
    ],
}  # fmt: skip


def resolve_universe(name: str) -> list[str]:
    """Return the tickers of a named universe.

    Raises:
        KeyError: With the list of known names, if ``name`` is unknown.
    """
    try:
        return list(UNIVERSES[name.lower()])
    except KeyError as exc:
        raise KeyError(f"Unknown universe '{name}'. Known: {sorted(UNIVERSES)}") from exc

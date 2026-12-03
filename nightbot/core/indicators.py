"""Indicators on closed candles only. Plain Python so every number can be checked by hand."""

from __future__ import annotations

from collections.abc import Sequence


def ema(values: Sequence[float], n: int) -> list[float]:
    """EMA seeded with the SMA of the first n values. Output aligned to values[n-1:]."""
    if len(values) < n:
        return []
    alpha = 2 / (n + 1)
    out = [sum(values[:n]) / n]
    for v in values[n:]:
        out.append(out[-1] + alpha * (v - out[-1]))
    return out


def true_ranges(h: Sequence[float], low: Sequence[float], c: Sequence[float]) -> list[float]:
    if not c:
        return []
    return [h[0] - low[0]] + [max(h[i] - low[i], abs(h[i] - c[i - 1]), abs(low[i] - c[i - 1]))
                              for i in range(1, len(c))]


def atr(h: Sequence[float], low: Sequence[float], c: Sequence[float], n: int) -> list[float]:
    """Wilder ATR. Output aligned to candles[n-1:]."""
    tr = true_ranges(h, low, c)
    if len(tr) < n:
        return []
    out = [sum(tr[:n]) / n]
    for x in tr[n:]:
        out.append((out[-1] * (n - 1) + x) / n)
    return out


def rsi(c: Sequence[float], n: int) -> list[float]:
    """Wilder RSI. Output aligned to closes[n:]."""
    if len(c) <= n:
        return []
    gains = [max(c[i] - c[i - 1], 0.0) for i in range(1, len(c))]
    losses = [max(c[i - 1] - c[i], 0.0) for i in range(1, len(c))]
    g, lo = sum(gains[:n]) / n, sum(losses[:n]) / n
    out = [100.0 if lo == 0 else 100 - 100 / (1 + g / lo)]
    for gi, li in zip(gains[n:], losses[n:], strict=True):
        g, lo = (g * (n - 1) + gi) / n, (lo * (n - 1) + li) / n
        out.append(100.0 if lo == 0 else 100 - 100 / (1 + g / lo))
    return out


def clip01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def pct(a: float, b: float) -> float:
    """Percent change from b to a."""
    return (a / b - 1) * 100 if b else 0.0

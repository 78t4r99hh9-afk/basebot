"""Chart card (page 7): 15m candles, resistance in yellow, VWAP dashed, magnet as a gray band, B/S on fills.

Plain SVG text, no chart library. The dashboard (step 17) and the morning review use the same card.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from html import escape

from agents.chart import Bar


@dataclass(frozen=True)
class Fill:
    ts: datetime
    side: str      # "B" or "S"
    px: float


@dataclass(frozen=True)
class Card:
    title: str
    subtitle: str
    bars: Sequence[Bar]
    resistance: float | None = None
    vwap: float | None = None
    magnet: tuple[float, float] | None = None      # band low, band high
    marked: datetime | None = None                 # the breakout candle
    fills: Sequence[Fill] = ()
    stops: Sequence[float] = ()                    # open positions' stops (red dashed)


W, H, PAD_L, PAD_R, PAD_T, PAD_B = 960, 480, 12, 84, 56, 28
BG, GRID, TEXT, UP, DOWN, RES, VW, MAG = ("#0f1115", "#262a33", "#c9ced8", "#2fbf71", "#e5484d", "#f5c542",
                                          "#7aa2f7", "#8a8f98")


def svg(card: Card) -> str:
    bars = list(card.bars)
    if not bars:
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="100%" ' \
               f'height="100%" fill="{BG}"/></svg>'
    prices = [b.h for b in bars] + [b.l for b in bars]
    prices += [p for p in (card.resistance, card.vwap) if p is not None]
    prices += list(card.magnet or ()) + list(card.stops)
    lo, hi = min(prices), max(prices)
    span = (hi - lo) or abs(hi) or 1
    lo, hi = lo - span / 20, hi + span / 20
    step = (W - PAD_L - PAD_R) / len(bars)

    def y(p: float) -> float:
        return PAD_T + (hi - p) / (hi - lo) * (H - PAD_T - PAD_B)

    def x(i: int) -> float:
        return PAD_L + (i + 1 / 2) * step

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="ui-monospace,Menlo,monospace">', f'<rect width="100%" height="100%" fill="{BG}"/>',
           f'<text x="{PAD_L}" y="22" fill="{TEXT}" font-size="16" font-weight="bold">{escape(card.title)}</text>',
           f'<text x="{PAD_L}" y="42" fill="{TEXT}" font-size="12">{escape(card.subtitle)}</text>']
    for k in range(5):
        p = lo + (hi - lo) * k / 4
        out.append(f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{y(p):.1f}" y2="{y(p):.1f}" stroke="{GRID}"/>'
                   f'<text x="{W - PAD_R + 6}" y="{y(p) + 4:.1f}" fill="{TEXT}" font-size="11">{p:.6g}</text>')
    if card.magnet:
        a, b = card.magnet
        out.append(f'<rect x="{PAD_L}" width="{W - PAD_L - PAD_R}" y="{y(b):.1f}" height="{max(y(a) - y(b), 2):.1f}" '
                   f'fill="{MAG}40"/>{label("magnet", y((a + b) / 2), MAG)}')
    out += candles(bars, card.marked, x, y, step)
    if card.resistance is not None:
        out.append(hline(card.resistance, y, RES, "") + label("resistance", y(card.resistance), RES))
    if card.vwap is not None:
        out.append(hline(card.vwap, y, VW, ' stroke-dasharray="6 4"') + label("VWAP", y(card.vwap), VW))
    for st in card.stops:
        out.append(hline(st, y, DOWN, ' stroke-dasharray="3 3"') + label("stop", y(st), DOWN))
    starts = [b.ts for b in bars]
    for f in card.fills:
        i = max(0, sum(1 for t in starts if t <= f.ts) - 1)
        color = UP if f.side == "B" else DOWN
        out.append(f'<circle cx="{x(i):.1f}" cy="{y(f.px):.1f}" r="8" fill="{color}"/>'
                   f'<text x="{x(i):.1f}" y="{y(f.px) + 4:.1f}" fill="{BG}" font-size="11" text-anchor="middle" '
                   f'font-weight="bold">{f.side}</text>')
    out.append(f'<text x="{PAD_L}" y="{H - 8}" fill="{TEXT}" font-size="11">{bars[0].ts:%m-%d %H:%M} UTC</text>'
               f'<text x="{W - PAD_R}" y="{H - 8}" fill="{TEXT}" font-size="11" text-anchor="end">'
               f'{bars[-1].ts:%m-%d %H:%M} UTC</text></svg>')
    return "\n".join(out)


def candles(bars: Sequence[Bar], marked: datetime | None, fx: Callable[[int], float], fy: Callable[[float], float],
            step: float) -> list[str]:
    out = []
    body_w = max(step * 3 / 5, 1)
    for i, b in enumerate(bars):
        color = UP if b.c >= b.o else DOWN
        top, bot = fy(max(b.o, b.c)), fy(min(b.o, b.c))
        out.append(f'<line x1="{fx(i):.1f}" x2="{fx(i):.1f}" y1="{fy(b.h):.1f}" y2="{fy(b.l):.1f}" stroke="{color}"/>'
                   f'<rect x="{fx(i) - body_w / 2:.1f}" y="{top:.1f}" width="{body_w:.1f}" '
                   f'height="{max(bot - top, 1):.1f}" fill="{color}"/>')
        if marked is not None and b.ts == marked:
            out.append(f'<rect x="{fx(i) - step / 2:.1f}" y="{PAD_T}" width="{step:.1f}" height="{H - PAD_T - PAD_B}" '
                       f'fill="none" stroke="{RES}" stroke-dasharray="2 3"/>')
    return out


def hline(p: float, y: Callable[[float], float], color: str, extra: str) -> str:
    return f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{y(p):.1f}" y2="{y(p):.1f}" stroke="{color}" ' \
           f'stroke-width="2"{extra}/>'


def label(text: str, yy: float, color: str) -> str:
    return f'<text x="{W - PAD_R + 6}" y="{yy - 6:.1f}" fill="{color}" font-size="11">{text}</text>'

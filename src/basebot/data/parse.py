"""Strict converters for untrusted JSON. Anything odd raises ParseError."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

from basebot.constants import ADDRESS_HEX_CHARS, HEX_BASE, MS_PER_SECOND
from basebot.types import normalize_address, normalize_pool_id


class ParseError(ValueError):
    pass


def address(v: Any) -> str:
    if not isinstance(v, str):
        raise ParseError(f"address must be a string, got {type(v).__name__}")
    try:
        return normalize_address(v)
    except ValueError as e:
        raise ParseError(str(e)) from e


def pool_id(v: Any) -> str:
    if not isinstance(v, str):
        raise ParseError(f"pool id must be a string, got {type(v).__name__}")
    try:
        return normalize_pool_id(v)
    except ValueError as e:
        raise ParseError(str(e)) from e


def is_address(v: Any) -> bool:
    try:
        address(v)
    except ParseError:
        return False
    return True


def num(v: Any) -> float:
    """Number from a JSON number or numeric string. Rejects bools, NaN and inf."""
    if isinstance(v, bool) or v is None:
        raise ParseError(f"not a number: {v!r}")
    if isinstance(v, int | float):
        f = float(v)
    elif isinstance(v, str):
        try:
            f = float(v.strip())
        except ValueError as e:
            raise ParseError(f"not a number: {v!r}") from e
    else:
        raise ParseError(f"not a number: {v!r}")
    if not math.isfinite(f):
        raise ParseError(f"non-finite number: {v!r}")
    return f


def opt_num(v: Any) -> float | None:
    return None if v is None or v == "" else num(v)


def integer(v: Any) -> int:
    f = num(v)
    if not f.is_integer():
        raise ParseError(f"not an integer: {v!r}")
    return int(f)


def flag01(v: Any) -> bool | None:
    """GoPlus-style "0"/"1" flag. Missing or empty is None (unknown)."""
    if v is None or v == "":
        return None
    if v in ("0", 0):
        return False
    if v in ("1", 1):
        return True
    raise ParseError(f"not a 0/1 flag: {v!r}")


def iso_datetime(v: Any) -> datetime:
    if not isinstance(v, str):
        raise ParseError(f"timestamp must be a string: {v!r}")
    try:
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError as e:
        raise ParseError(f"bad timestamp: {v!r}") from e
    if dt.tzinfo is None:
        raise ParseError(f"timestamp without timezone: {v!r}")
    return dt.astimezone(UTC)


def epoch_ms(v: Any) -> datetime:
    return datetime.fromtimestamp(num(v) / MS_PER_SECOND, tz=UTC)


def hex_int(word: str) -> int:
    try:
        return int(word, HEX_BASE)
    except ValueError as e:
        raise ParseError(f"bad hex: {word!r}") from e


def int_to_address(n: int) -> str:
    """ABI address word (as an integer) -> checksum-free lowercase 0x address."""
    if n < 0 or len(f"{n:x}") > ADDRESS_HEX_CHARS:  # must fit in 160 bits
        raise ParseError(f"address word out of range: {n}")
    return address(f"0x{n:0{ADDRESS_HEX_CHARS}x}")


def word_to_address(word: str) -> str:
    return address("0x" + word[-ADDRESS_HEX_CHARS:])


def obj(v: Any, what: str) -> dict[str, Any]:
    if not isinstance(v, dict):
        raise ParseError(f"{what}: expected object, got {type(v).__name__}")
    return v


def arr(v: Any, what: str) -> list[Any]:
    if not isinstance(v, list):
        raise ParseError(f"{what}: expected array, got {type(v).__name__}")
    return v

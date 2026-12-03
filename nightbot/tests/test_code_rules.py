"""Page 2 code rules that a machine can check: functions under 60 lines, no print()."""

from __future__ import annotations

import ast
from pathlib import Path

from core import config
from core.logs import drop_secrets

ROOT = Path(__file__).resolve().parent.parent


def sources() -> list[Path]:
    return [p for p in ROOT.rglob("*.py") if ".venv" not in p.parts]


def test_functions_under_limit() -> None:
    limit = config.load().get("desk.function_max_lines")
    long = []
    for path in sources():
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                n = (node.end_lineno or node.lineno) - node.lineno + 1
                if n >= limit:
                    long.append(f"{path.relative_to(ROOT)}:{node.name} {n} lines")
    assert long == []


def test_no_print() -> None:
    calls = [
        f"{p.relative_to(ROOT)}:{n.lineno}"
        for p in sources() if "tests" not in p.parts
        for n in ast.walk(ast.parse(p.read_text()))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"
    ]
    assert calls == []


def test_secrets_masked_but_ordinary_words_kept() -> None:
    ev = drop_secrets(None, "info", {"api_key": "abc", "TELEGRAM_TOKEN": "x", "leveraged token": 1, "event": "e"})
    assert ev == {"api_key": "***", "TELEGRAM_TOKEN": "***", "leveraged token": 1, "event": "e"}

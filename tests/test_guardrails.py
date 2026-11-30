"""Structural guardrails for this paper-only build.

1. No wallet, key or transaction-signing code anywhere in src/.
2. No numeric limits hardcoded in src/: every threshold must come from risk.yaml.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from tests.conftest import REPO

SRC = REPO / "src" / "basebot"
PY_FILES = sorted(SRC.rglob("*.py"))

FORBIDDEN = re.compile(
    r"eth_account|private_?key|mnemonic|seed_?phrase|keystore|"
    r"sign_transaction|send_raw_transaction|signTransaction|"
    r"from\s+web3|import\s+web3|solders|LocalAccount",
    re.IGNORECASE,
)

# Unit-conversion constants only (zero, one, percent, basis points).
ALLOWED_NUMBERS = {0, 1, 100, 10_000}


def test_src_files_found() -> None:
    assert PY_FILES, "guardrail tests scanned nothing"


def test_no_signing_or_key_material() -> None:
    hits = [
        f"{f.relative_to(REPO)}:{n}: {line.strip()}"
        for f in PY_FILES
        for n, line in enumerate(f.read_text().splitlines(), 1)
        if FORBIDDEN.search(line)
    ]
    assert not hits, "forbidden live-trading code found:\n" + "\n".join(hits)


def test_no_hardcoded_numeric_limits() -> None:
    hits: list[str] = []
    for f in PY_FILES:
        for node in ast.walk(ast.parse(f.read_text())):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, int | float)
                and not isinstance(node.value, bool)
                and node.value not in ALLOWED_NUMBERS
            ):
                hits.append(f"{f.relative_to(REPO)}:{node.lineno}: {node.value!r}")
    assert not hits, "numeric literals in src (move limits to config/risk.yaml):\n" + "\n".join(
        hits
    )


def test_no_runtime_dependency_on_web3() -> None:
    text = (REPO / "pyproject.toml").read_text()
    assert "web3" not in text and "eth-account" not in text


def test_guardrail_regex_catches_examples() -> None:
    examples = ("from eth_account import Account", "PRIVATE_KEY = x", "w3.send_raw_transaction")
    for bad in examples:
        assert FORBIDDEN.search(bad)
    assert not FORBIDDEN.search("def evaluate(self, decision): ...")


def test_dummy_file_check(tmp_path: Path) -> None:
    f = tmp_path / "x.py"
    f.write_text("LIMIT = 0.05\n")
    consts = [n.value for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.Constant)]
    assert 0.05 in consts and 0.05 not in ALLOWED_NUMBERS

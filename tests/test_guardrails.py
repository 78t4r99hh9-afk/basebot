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
    r"sign_transaction|send_raw_transaction|signTransaction|sendRawTransaction|"
    r"eth_sendTransaction|eth_sign|personal_sign|"
    r"from\s+web3|import\s+web3|solders|LocalAccount",
    re.IGNORECASE,
)

# Unit-conversion constants only (zero, one, percent, basis points).
ALLOWED_NUMBERS = {0, 1, 100, 10_000}
# Protocol/unit constants live here and only here; checked by name below.
CONSTANTS = SRC / "constants.py"
# Whole words only, so SECONDS_PER_MINUTE is fine but MAX_SLIPPAGE is not.
LIMIT_WORDS = {"MAX", "MIN", "LIMIT", "THRESHOLD", "CAP", "CEILING", "FLOOR", "BUDGET", "TTL"}
# Print-only CLI code: column widths are not limits.
# CLI/report files: display settings and proof test data only, never trading limits.
PRESENTATION = {SRC / "scan.py", SRC / "quote.py", SRC / "regimes" / "__main__.py"}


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
        if f == CONSTANTS or f in PRESENTATION:
            continue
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


def test_constants_module_holds_no_limits() -> None:
    tree = ast.parse(CONSTANTS.read_text())
    names = [
        t.id
        for n in tree.body
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    ]
    assert names
    bad = [n for n in names if LIMIT_WORDS & set(n.upper().split("_"))]
    assert not bad, f"limit-like names belong in config/risk.yaml: {bad}"


def test_rpc_is_read_only() -> None:
    from basebot.data.rpc import ALLOWED_METHODS

    assert {"eth_call", "eth_blockNumber"} == ALLOWED_METHODS


def test_transports_expose_no_write_verbs() -> None:
    from basebot.data import http

    for cls in (http.HttpxTransport, http.RecordingTransport, http.FixtureTransport):
        verbs = {m for m in dir(cls) if m.split("_")[0] in {"put", "patch", "delete"}}
        assert not verbs, f"{cls.__name__} exposes {verbs}"

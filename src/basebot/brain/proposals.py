"""Proposal lifecycle: validate -> store (pending) -> evaluate offline -> human apply/reject.

Nothing here runs on the order path. `apply` is the only function that writes
strategy.yaml, it requires an operator name, and it edits only the target lines
so comments survive. Applying any change alters the strategy fingerprint, which
invalidates the calibration until it is refit.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from basebot.brain.schema import Proposal
from basebot.config import (
    BRAIN_SECTION_CEILING,
    BrainConfig,
    ConfigError,
    StrategyConfig,
    parse_strategy_config,
)
from basebot.constants import ERROR_SNIPPET_CHARS


class Status(StrEnum):
    INVALID = "invalid"  # failed validation; never applicable
    PENDING = "pending"
    APPLIED = "applied"
    REJECTED = "rejected"


class StoredProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    created_at: datetime
    status: Status
    proposal: Proposal
    base_fingerprint: str
    validation_errors: list[str]
    evaluation: dict[str, Any] | None = None
    decided_by: str | None = None
    decided_at: datetime | None = None


class ProposalError(Exception):
    pass


def _set_path(d: dict[str, Any], path: str, value: Any) -> None:
    section, key = path.split(".")
    if section not in d or not isinstance(d[section], dict) or key not in d[section]:
        raise ProposalError(f"unknown key {path}")
    d[section][key] = value


def candidate_raw(
    base_raw: dict[str, Any], p: Proposal, cfg: BrainConfig
) -> tuple[dict[str, Any], list[str]]:
    """Apply a proposal to a copy of the raw strategy dict. Returns (raw, errors)."""
    errors: list[str] = []
    raw = copy.deepcopy(base_raw)
    if not p.changes:
        errors.append("proposal has no changes")
    seen: set[str] = set()
    for c in p.changes:
        parts = c.path.split(".")
        if len(parts) != len(("section", "key")):
            errors.append(f"{c.path}: path must be section.key")
            continue
        section = parts[0]
        if section not in BRAIN_SECTION_CEILING or section not in cfg.allowed_sections:
            errors.append(f"{c.path}: section '{section}' is not open to the brain")
            continue
        if c.path in seen:
            errors.append(f"{c.path}: changed twice")
            continue
        seen.add(c.path)
        try:
            value = json.loads(c.value_json)
        except json.JSONDecodeError:
            errors.append(f"{c.path}: value is not JSON")
            continue
        try:
            _set_path(raw, c.path, value)
        except ProposalError as e:
            errors.append(str(e))
    if not errors:
        try:
            cand = parse_strategy_config(yaml.safe_dump(raw))
        except ConfigError as e:
            errors.append(f"strategy config rejects it: {str(e)[:ERROR_SNIPPET_CHARS]}")
        else:
            base = parse_strategy_config(yaml.safe_dump(base_raw))
            if cand.fingerprint() == base.fingerprint():
                errors.append("proposal changes nothing")
    return raw, errors


def proposal_id(p: Proposal, base_fingerprint: str) -> str:
    blob = json.dumps(p.model_dump(), sort_keys=True) + base_fingerprint
    return hashlib.sha256(blob.encode()).hexdigest()[: len("0123456789ab")]


class ProposalStore:
    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)
        self.eval_log = self.dir / "evaluations.json"

    def path(self, pid: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]+", pid):
            raise ProposalError("bad proposal id")
        return self.dir / f"{pid}.json"

    def save(self, sp: StoredProposal) -> None:
        self.path(sp.id).write_text(sp.model_dump_json(indent=1))

    def load(self, pid: str) -> StoredProposal:
        p = self.path(pid)
        if not p.exists():
            raise ProposalError(f"no proposal {pid}")
        return StoredProposal.model_validate_json(p.read_text())

    def all(self) -> list[StoredProposal]:
        out = [
            StoredProposal.model_validate_json(f.read_text())
            for f in self.dir.glob("*.json")
            if f.name != self.eval_log.name
        ]
        return sorted(out, key=lambda s: s.created_at)

    def evaluations(self, window_key: str) -> int:
        log = json.loads(self.eval_log.read_text()) if self.eval_log.exists() else {}
        return int(log.get(window_key, 0))

    def count_evaluation(self, window_key: str) -> int:
        log = json.loads(self.eval_log.read_text()) if self.eval_log.exists() else {}
        log[window_key] = int(log.get(window_key, 0)) + 1
        self.eval_log.write_text(json.dumps(log, indent=1, sort_keys=True))
        return int(log[window_key])


def register(
    p: Proposal,
    base_raw: dict[str, Any],
    strat: StrategyConfig,
    cfg: BrainConfig,
    store: ProposalStore,
    now: datetime,
) -> StoredProposal:
    _, errors = candidate_raw(base_raw, p, cfg)
    sp = StoredProposal(
        id=proposal_id(p, strat.fingerprint()),
        created_at=now,
        status=Status.INVALID if errors else Status.PENDING,
        proposal=p,
        base_fingerprint=strat.fingerprint(),
        validation_errors=errors,
    )
    store.save(sp)
    return sp


# ---- applying to strategy.yaml (human only) -------------------------------------------


def _edit_yaml_text(text: str, path: str, value: Any) -> str:
    """Replace one `key: value` line inside `section:` keeping indentation and comment."""
    section, key = path.split(".")
    lines = text.splitlines(keepends=True)
    in_section = False
    for i, line in enumerate(lines):
        if re.match(rf"^{re.escape(section)}:\s*(#.*)?$", line):
            in_section = True
            continue
        if in_section and re.match(r"^\S", line):
            break
        m = re.match(
            rf"^(?P<head>\s+{re.escape(key)}:\s*)(?P<val>.*?)(?P<comment>\s+#.*)?(?P<eol>\r?\n)?$",
            line,
        )
        if in_section and m:
            rendered = json.dumps(value)  # JSON scalars and lists are valid YAML
            lines[i] = f"{m['head']}{rendered}{m['comment'] or ''}{m['eol'] or ''}"
            return "".join(lines)
    raise ProposalError(f"could not locate {path} in strategy.yaml")


def apply(
    pid: str,
    operator: str,
    strategy_path: Path,
    cfg: BrainConfig,
    store: ProposalStore,
    now: datetime,
) -> StoredProposal:
    if not operator.strip():
        raise ProposalError("operator name required")
    sp = store.load(pid)
    if sp.status is not Status.PENDING:
        raise ProposalError(f"proposal is {sp.status}, not pending")
    text = strategy_path.read_text()
    base_raw = yaml.safe_load(text)
    current = parse_strategy_config(text)
    if current.fingerprint() != sp.base_fingerprint:
        raise ProposalError("strategy.yaml changed since this proposal was made; regenerate it")
    raw, errors = candidate_raw(base_raw, sp.proposal, cfg)
    if errors:
        raise ProposalError("; ".join(errors))
    new_text = text
    for c in sp.proposal.changes:
        new_text = _edit_yaml_text(new_text, c.path, json.loads(c.value_json))
    if yaml.safe_load(new_text) != raw:
        raise ProposalError("line edit did not produce the expected config; aborting")
    parse_strategy_config(new_text)  # raises ConfigError if somehow invalid
    backup = strategy_path.with_suffix(f".yaml.bak-{now:%Y%m%dT%H%M%S}")
    backup.write_text(text)
    strategy_path.write_text(new_text)
    sp = sp.model_copy(
        update={"status": Status.APPLIED, "decided_by": operator.strip(), "decided_at": now}
    )
    store.save(sp)
    return sp


def reject(pid: str, operator: str, store: ProposalStore, now: datetime) -> StoredProposal:
    if not operator.strip():
        raise ProposalError("operator name required")
    sp = store.load(pid)
    if sp.status is not Status.PENDING:
        raise ProposalError(f"proposal is {sp.status}, not pending")
    sp = sp.model_copy(
        update={"status": Status.REJECTED, "decided_by": operator.strip(), "decided_at": now}
    )
    store.save(sp)
    return sp

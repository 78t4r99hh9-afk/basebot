"""`python -m basebot.brain {review,list,show,apply,reject}`

review              build the system summary, ask the brain, validate and evaluate its
                    proposals, write a report (Markdown + JSON). Places no orders and
                    changes no configuration.
list                list proposals and their status
show ID             print one proposal with its validation and evaluation
apply ID --operator NAME    human only: write the change into config/strategy.yaml
reject ID --operator NAME   human only: mark the proposal rejected
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from basebot.brain.client import AnthropicBrain, Brain, BrainError, BrainUsage
from basebot.brain.context import build_context
from basebot.brain.evaluate import evaluate
from basebot.brain.proposals import (
    ProposalError,
    ProposalStore,
    Status,
    StoredProposal,
    apply,
    register,
    reject,
)
from basebot.brain.schema import NightlyReview
from basebot.config import (
    ConfigError,
    load_brain_config,
    load_execution_config,
    load_risk_config,
    load_strategy_config,
)
from basebot.execution.ledger import Ledger
from basebot.reflex.model import CalibrationArtifact
from basebot.research.dataset import prepare
from basebot.research.history import load_all

STRATEGY = Path("config/strategy.yaml")


def _history(store: ProposalStore) -> list[dict[str, Any]]:
    out = []
    for sp in store.all():
        ev = sp.evaluation or {}
        cand = ev.get("candidate") if isinstance(ev, dict) else None
        out.append(
            {
                "title": sp.proposal.title,
                "status": str(sp.status),
                "changes": {c.path: c.value_json for c in sp.proposal.changes},
                "validation_errors": sp.validation_errors,
                "evaluated_candidate": cand,
            }
        )
    return out


def build_review_context(now: datetime) -> dict[str, Any]:
    """Exactly what `review` would send to the model, without calling it."""
    risk = load_risk_config("config/risk.yaml")
    ex = load_execution_config("config/execution.yaml")
    strat = load_strategy_config(STRATEGY)
    cfg = load_brain_config("config/brain.yaml")
    art = CalibrationArtifact.load(Path(strat.research.artifact_path))
    hs = load_all(Path(strat.research.history_dir))
    ledger_path = Path(ex.ledger.path)
    ledger = (
        Ledger.open(ledger_path, risk.starting_equity_paper, now) if ledger_path.exists() else None
    )
    store = ProposalStore(Path(cfg.proposals_dir))
    window = art.test_window[0].isoformat() if art else "none"
    return build_context(
        now=now,
        risk=risk,
        strat=strat,
        ex=ex,
        art=art,
        prepared=[prepare(h, strat, ex) for h in hs],
        ledger=ledger,
        proposal_history=_history(store),
        test_window_evaluations=store.evaluations(window),
        symbol_max_len=cfg.symbol_max_len,
    )


def run_review(
    brain: Brain, now: datetime, evaluate_proposals: bool
) -> tuple[Path, list[StoredProposal]]:
    risk = load_risk_config("config/risk.yaml")
    ex = load_execution_config("config/execution.yaml")
    strat = load_strategy_config(STRATEGY)
    cfg = load_brain_config("config/brain.yaml")
    base_raw = yaml.safe_load(STRATEGY.read_text())
    art = CalibrationArtifact.load(Path(strat.research.artifact_path))
    hs = load_all(Path(strat.research.history_dir))
    prepared = [prepare(h, strat, ex) for h in hs]
    ledger_path = Path(ex.ledger.path)
    ledger = (
        Ledger.open(ledger_path, risk.starting_equity_paper, now) if ledger_path.exists() else None
    )
    store = ProposalStore(Path(cfg.proposals_dir))
    window = art.test_window[0].isoformat() if art else "none"
    ctx = build_context(
        now=now,
        risk=risk,
        strat=strat,
        ex=ex,
        art=art,
        prepared=prepared,
        ledger=ledger,
        proposal_history=_history(store),
        test_window_evaluations=store.evaluations(window),
        symbol_max_len=cfg.symbol_max_len,
    )
    review, usage = brain.review(ctx)
    stored = []
    for p in review.proposals:
        sp = register(p, base_raw, strat, cfg, store, now)
        if evaluate_proposals and sp.status is Status.PENDING and hs:
            sp = sp.model_copy(
                update={"evaluation": evaluate(sp, base_raw, cfg, risk, ex, hs, store)}
            )
            store.save(sp)
        stored.append(sp)
    path = write_report(Path(cfg.report_dir), now, review, usage, stored, ctx)
    return path, stored


def write_report(
    directory: Path,
    now: datetime,
    review: NightlyReview,
    usage: BrainUsage,
    stored: list[StoredProposal],
    ctx: dict[str, Any],
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"review-{now:%Y%m%dT%H%M%SZ}"
    lines = [
        f"# Nightly review {now:%Y-%m-%d %H:%M} UTC",
        "",
        f"Model: {usage.model}{' (fallback)' if usage.fell_back else ''}. "
        f"Tokens: {usage.input_tokens} in, {usage.output_tokens} out. Paper only.",
        "",
        "## Summary",
        review.summary,
        "",
        "## Observations",
        *[f"- {o}" for o in review.observations],
        "",
        "## Concerns",
        *([f"- **{c.severity}**: {c.text}" for c in review.concerns] or ["- none"]),
        "",
        "## Proposals",
        "Nothing is applied without `python -m basebot.brain apply ID --operator NAME`.",
    ]
    if not stored:
        lines.append("- none")
    for sp in stored:
        p = sp.proposal
        lines += [
            "",
            f"### `{sp.id}` {p.title} ({sp.status})",
            f"- Hypothesis: {p.hypothesis}",
            "- Changes: " + ", ".join(f"`{c.path}` -> `{c.value_json}`" for c in p.changes),
            f"- Rationale: {p.rationale}",
            f"- Expected effect: {p.expected_effect}",
            f"- Overfitting risk: {p.overfitting_risk}",
        ]
        if sp.validation_errors:
            lines.append("- Rejected by validation: " + "; ".join(sp.validation_errors))
        if sp.evaluation:
            lines.append("- Offline evaluation: `" + json.dumps(sp.evaluation, default=str) + "`")
    lines += [
        "",
        "## Research questions",
        *([f"- {q}" for q in review.research_questions] or ["- none"]),
    ]
    md = directory / f"{stem}.md"
    md.write_text("\n".join(lines) + "\n")
    (directory / f"{stem}.json").write_text(
        json.dumps(
            {
                "review": review.model_dump(),
                "usage": usage.__dict__,
                "proposals": [s.model_dump(mode="json") for s in stored],
                "context": ctx,
            },
            indent=1,
            default=str,
        )
    )
    return md


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="basebot.brain")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("review")
    r.add_argument("--no-evaluate", action="store_true")
    r.add_argument("--dry-run", action="store_true", help="write the context; do not call the API")
    sub.add_parser("list")
    s = sub.add_parser("show")
    s.add_argument("id")
    for name in ("apply", "reject"):
        a = sub.add_parser(name)
        a.add_argument("id")
        a.add_argument("--operator", required=True)
    args = ap.parse_args(argv)
    now = datetime.now(UTC)
    try:
        cfg = load_brain_config("config/brain.yaml")
        store = ProposalStore(Path(cfg.proposals_dir))
        if args.cmd == "review" and args.dry_run:
            out = Path(cfg.report_dir) / f"context-{now:%Y%m%dT%H%M%SZ}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(build_review_context(now), indent=1, default=str))
            print(f"context (not sent): {out} ({out.stat().st_size} bytes)")
        elif args.cmd == "review":
            path, stored = run_review(AnthropicBrain(cfg), now, not args.no_evaluate)
            print(f"report: {path}")
            for sp in stored:
                print(f"  {sp.id} [{sp.status}] {sp.proposal.title}")
        elif args.cmd == "list":
            for sp in store.all():
                print(f"{sp.id} [{sp.status}] {sp.created_at:%Y-%m-%d} {sp.proposal.title}")
        elif args.cmd == "show":
            print(store.load(args.id).model_dump_json(indent=1))
        elif args.cmd == "apply":
            sp = apply(args.id, args.operator, STRATEGY, cfg, store, now)
            print(
                f"applied {sp.id} to {STRATEGY}; calibration is now invalid until you refit "
                "(python -m basebot.research fit)"
            )
        elif args.cmd == "reject":
            sp = reject(args.id, args.operator, store, now)
            print(f"rejected {sp.id}")
    except (ConfigError, ProposalError, BrainError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

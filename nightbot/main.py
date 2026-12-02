"""Starts the desk. On start it logs the config.yaml hash so every log knows which rules were live."""

from __future__ import annotations

import sys

import structlog

from core import config

log = structlog.get_logger(agent="desk")

NOT_BUILT = {"night": 4, "replay": 18, "web": 17, "review": 16, "model": 9}


def main(argv: list[str]) -> int:
    """Entry point: python main.py <command>."""
    cfg = config.load()
    log.info("config loaded", config_hash=cfg.hash, path=str(cfg.path))
    command = argv[1] if len(argv) > 1 else "night"
    if command == "hash":
        return 0
    step = NOT_BUILT.get(command)
    if step is None:
        log.error("unknown command", command=command)
        return 2
    log.warning("not built yet", command=command, step=step)
    return 3


if __name__ == "__main__":
    sys.exit(main(sys.argv))

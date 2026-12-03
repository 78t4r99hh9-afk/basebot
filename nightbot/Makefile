# Page 2 commands. Run from nightbot/.
PY := .venv/bin/python
N ?= 60
ID ?=

.PHONY: setup test night watchdog fake-night replay compare push-test web review model golive

setup:            ## venv, install, db init
	python3.12 -m venv .venv
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -e '.[dev]'
	mkdir -p data journal models replays
	$(PY) main.py hash

test:             ## all tests + lint + types + coverage over 80% (page 20)
	$(PY) -m pytest -q --cov --cov-report=term:skip-covered
	$(PY) -m ruff check .
	$(PY) -m mypy .

night:            ## start the loop now
	$(PY) main.py night

watchdog:         ## separate process: restarts main.py once, then pushes DESK DOWN
	$(PY) watchdog.py

fake-night:       ## step 4 proof: a scripted 8-hour night; log in tests/replay/out/fake_night.log
	$(PY) -m pytest -q tests/replay/test_fake_night.py

replay:           ## replay the last N nights (default 60)
	$(PY) main.py replay --n $(or $(N),60)

web:              ## dashboard on 127.0.0.1:8080
	$(PY) main.py web

compare:          ## a rule change: config.yaml vs config.test.yaml on the same nights, side by side
	$(PY) main.py compare --n $(or $(N),60)

push-test:        ## one test push through your own Telegram bot
	$(PY) main.py push-test

golive:           ## page 19 checklist and gates for the current stage (changes nothing)
	$(PY) main.py golive

review:           ## last morning review again
	$(PY) main.py review

model:            ## roll back to a model: make model ID=2026-11-29
	$(PY) main.py model --id $(ID)

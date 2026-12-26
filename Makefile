PY := .venv/bin/python

.PHONY: setup test eval security app
setup:            ## create the virtual environment and install everything
	python3 -m venv .venv && $(PY) -m pip install -q --upgrade "pip>=26.2" && $(PY) -m pip install -q -r requirements-dev.txt
test:
	$(PY) -m pytest -q
eval:             ## score the method against known truth (no model calls)
	$(PY) -m agent.evaluate
security:
	$(PY) -m pip_audit
	$(PY) -m bandit -q -r agents
app:
	$(PY) -m streamlit run agent/app.py

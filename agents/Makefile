PYTHON ?= python3.11
RUFF = $(PYTHON) -m ruff
PYTEST = $(PYTHON) -m pytest

.PHONY: check fix format-check lint typecheck test-fast test-all coverage

check: format-check lint typecheck test-fast

fix:
	$(RUFF) format .
	$(RUFF) check --fix .

format-check:
	$(RUFF) format --check .

lint:
	$(RUFF) check .
	$(RUFF) check --extend-select ANN edith

typecheck:
	$(PYTHON) -m mypy edith

test-fast:
	$(PYTEST) -m "not slow and not integration" --cov=edith --cov-report=term-missing --cov-report=xml

test-all:
	$(PYTEST) --cov=edith --cov-report=term-missing --cov-report=xml

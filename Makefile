.PHONY: install lint typecheck test test-fast check demo baseline docker clean

PY ?= python

install:          ## Install the package with dev dependencies (editable)
	$(PY) -m pip install -e ".[dev]"

lint:             ## Ruff lint + format check
	ruff check .
	ruff format --check .

typecheck:        ## mypy --strict
	mypy

test:             ## Full test suite with coverage
	$(PY) -m pytest --cov=sigeval --cov-report=term-missing

test-fast:        ## Skip the statistical calibration tests
	$(PY) -m pytest -m "not slow"

check: lint typecheck test

demo:             ## Run the offline demo: baseline vs a regressing candidate
	sigeval run examples/rag_demo/baseline.yaml -o runs/baseline.json
	sigeval run examples/rag_demo/candidate.yaml -o runs/candidate.json
	sigeval compare runs/baseline.json runs/candidate.json \
	  --policy examples/rag_demo/baseline.yaml \
	  --md reports/report.md --html reports/report.html || true
	@echo "Open reports/report.html"

baseline:         ## Refresh the committed CI baseline
	sigeval run examples/rag_demo/baseline.yaml -o baselines/rag_demo.json --no-cache

docker:
	docker build -t sigeval .

clean:
	rm -rf .sigeval runs reports .pytest_cache .mypy_cache .ruff_cache .coverage

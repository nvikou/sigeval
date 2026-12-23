.PHONY: install lint typecheck test test-fast check demo demo-import baseline docker clean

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

demo-import:      ## Import the promptfoo example runs and compare them
	sigeval import promptfoo examples/promptfoo/results/baseline.json -o runs/pf_baseline.json --tag-field topic
	sigeval import promptfoo examples/promptfoo/results/candidate.json -o runs/pf_candidate.json --tag-field topic
	sigeval compare runs/pf_baseline.json runs/pf_candidate.json --md reports/pf_report.md || true
	sigeval power runs/pf_baseline.json runs/pf_candidate.json --effect 0.03

baseline:         ## Refresh the committed CI baseline
	sigeval run examples/rag_demo/baseline.yaml -o baselines/rag_demo.json --no-cache

docker:
	docker build -t sigeval .

clean:
	rm -rf .sigeval runs reports .pytest_cache .mypy_cache .ruff_cache .coverage

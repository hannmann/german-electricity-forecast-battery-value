.PHONY: install test lint reproduce refresh-data clean

PYTHON ?= python3
PYTHONPATH := src

install:
	$(PYTHON) -m pip install -e '.[dev]'

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src scripts tests

reproduce: test
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/run_analysis.py
	git diff --exit-code -- reports/result_summary.csv reports/revenue_differences.csv

refresh-data:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/download_data.py --refresh

clean:
	rm -rf .pytest_cache .ruff_cache output

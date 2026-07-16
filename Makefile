.PHONY: help install dev test lint fmt sim bench route gen-triton api clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Install the package (core deps only)
	pip install -e .

dev:  ## Install with dev + api + serving extras
	pip install -e ".[dev,api,serving]"

test:  ## Run the test suite
	pytest

lint:  ## Lint with ruff
	ruff check src tests

fmt:  ## Auto-format with ruff
	ruff check --fix src tests
	ruff format src tests

sim:  ## Run the H100 scheduler autoscaling simulation
	python -m h100sched.cli sim --minutes 30 --seed 7

bench:  ## Run the Triton VLA latency benchmark (mock backend)
	python -m h100sched.cli bench --requests 2000

route:  ## Demo complexity-based model switching + token savings
	python -m h100sched.cli route --requests 500

gen-triton:  ## Generate a Triton model repository for the VLA ensemble
	python -m h100sched.cli gen-triton --out ./model_repository

api:  ## Run the FastAPI gateway (requires .[api])
	uvicorn h100sched.api.server:app --host 0.0.0.0 --port 8080 --reload

clean:  ## Remove build/test artifacts
	rm -rf build dist *.egg-info .pytest_cache .coverage htmlcov model_repository
	find . -type d -name __pycache__ -exec rm -rf {} +

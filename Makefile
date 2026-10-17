.PHONY: build install dev test bench lint fmt clean notebook run

build:
	python setup.py build_ext --inplace

install:
	pip install -e ".[dev]"

dev: install build

test:
	pytest -v --cov=lobsim --cov-report=term-missing

bench:
	python benchmarks/bench_engine.py

lint:
	ruff check lobsim tests
	mypy lobsim

fmt:
	ruff format lobsim tests

clean:
	rm -rf build dist *.egg-info __pycache__ .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	rm -f lobsim/engine/_book.cpp lobsim/engine/_book*.so lobsim/engine/_book*.pyd lobsim/engine/_book.html
	find . -type d -name __pycache__ -exec rm -rf {} +

run:
	python -m lobsim run --config configs/default.yaml --steps 50000 --seed 42 --out results/

notebook:
	jupyter nbconvert --to notebook --execute notebooks/analysis.ipynb --output analysis.executed.ipynb

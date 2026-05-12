.PHONY: all format lint test tests test-unit test-integration test_watch integration_tests docker-up docker-test docker-ingest-corpus docker-eval docker-down check-env check-env-docker ingest-corpus build-corpus-benchmark eval langsmith-eval help extended_tests

# Default target executed when no arguments are given to make.
all: help

# Define a variable for the test file path.
TEST_FILE ?= tests/

test:
	LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false python -m pytest $(TEST_FILE)

tests: test

test-unit:
	LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false python -m pytest tests/unit_tests

test-integration:
	LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false python -m pytest tests/integration_tests

langsmith-eval:
	LANGSMITH_TRACING=true LANGCHAIN_TRACING_V2=true python -m pytest tests/integration_tests

check-env:
	python scripts/check_env.py --env-file .env

check-env-docker:
	python scripts/check_env.py --env-file .env --docker

ingest-corpus:
	PYTHONPATH=src ALLOW_NETWORK=$(ALLOW_NETWORK) python scripts/ingest_corpus.py $(INGEST_ARGS)

build-corpus-benchmark:
	PYTHONPATH=src python scripts/build_corpus_benchmark.py $(BENCHMARK_ARGS)

eval:
	PYTHONPATH=src LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false python scripts/evaluate_research_agent.py $(EVAL_ARGS)

test_watch:
	python -m ptw --snapshot-update --now . -- -vv tests/unit_tests

test_profile:
	python -m pytest -vv tests/unit_tests/ --profile-svg

extended_tests:
	python -m pytest --only-extended $(TEST_FILE)

docker-up:
	docker compose up -d --build

docker-test:
	docker compose run --rm app env LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false python -m pytest tests

docker-ingest-corpus:
	docker compose run --rm app env PYTHONPATH=src ALLOW_NETWORK=$(ALLOW_NETWORK) python scripts/ingest_corpus.py $(INGEST_ARGS)

docker-eval:
	docker compose run --rm app env PYTHONPATH=src LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false python scripts/evaluate_research_agent.py $(EVAL_ARGS)

docker-down:
	docker compose down -v


######################
# LINTING AND FORMATTING
######################

# Define a variable for Python and notebook files.
PYTHON_FILES=src/
MYPY_CACHE=.mypy_cache
lint format: PYTHON_FILES=.
lint_diff format_diff: PYTHON_FILES=$(shell git diff --name-only --diff-filter=d main | grep -E '\.py$$|\.ipynb$$')
lint_package: PYTHON_FILES=src
lint_tests: PYTHON_FILES=tests
lint_tests: MYPY_CACHE=.mypy_cache_test

lint lint_diff lint_package lint_tests:
	python -m ruff check .
	[ "$(PYTHON_FILES)" = "" ] || python -m ruff format $(PYTHON_FILES) --diff
	[ "$(PYTHON_FILES)" = "" ] || python -m ruff check --select I $(PYTHON_FILES)
	[ "$(PYTHON_FILES)" = "" ] || python -m mypy --strict $(PYTHON_FILES)
	[ "$(PYTHON_FILES)" = "" ] || mkdir -p $(MYPY_CACHE) && python -m mypy --strict $(PYTHON_FILES) --cache-dir $(MYPY_CACHE)

format format_diff:
	ruff format $(PYTHON_FILES)
	ruff check --select I --fix $(PYTHON_FILES)

spell_check:
	codespell --toml pyproject.toml

spell_fix:
	codespell --toml pyproject.toml -w

######################
# HELP
######################

help:
	@echo '----'
	@echo 'format                       - run code formatters'
	@echo 'lint                         - run linters'
	@echo 'test                         - run unit tests'
	@echo 'test-unit                    - run unit tests'
	@echo 'test-integration             - run integration tests'
	@echo 'langsmith-eval               - run integration tests with LangSmith tracing enabled'
	@echo 'check-env                    - validate local environment variables without printing secrets'
	@echo 'check-env-docker             - validate Docker environment variables and container hostnames'
	@echo 'ingest-corpus                - ingest local demo papers, or public arXiv corpus with ALLOW_NETWORK=1'
	@echo 'build-corpus-benchmark       - build corpus-aligned benchmark tasks from Chroma'
	@echo 'eval                         - run offline deterministic research-agent evaluation'
	@echo 'docker-up                    - build and start Docker services'
	@echo 'docker-test                  - run tests inside Docker Compose app service'
	@echo 'docker-ingest-corpus         - ingest corpus inside Docker Compose app service'
	@echo 'docker-eval                  - run evaluation inside Docker Compose app service'
	@echo 'docker-down                  - stop Docker services and remove volumes'
	@echo 'tests                        - run tests'
	@echo 'test TEST_FILE=<test_file>   - run all tests in file'
	@echo 'test_watch                   - run unit tests in watch mode'

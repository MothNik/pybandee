# === Constants ===

# the source directories which are being checked
SRC_DIRS = ./src ./tests

# the command prefix to run tools in the project environment without syncing it, so
# the dependencies selected by the install targets are kept
UV_RUN = uv run --no-sync

# === Package and Dependencies ===

# Installing the package with its runtime dependencies only
.PHONY: install
install:
	@echo Installing the package with its runtime dependencies ...
	uv sync --no-dev

# Installing the package with all extras and the development dependencies
.PHONY: install.dev
install.dev:
	@echo Installing the package with all extras and the development dependencies ...
	uv sync --all-extras

# Installing the package with the dependencies for CI
.PHONY: install.git_ci
install.git_ci:
	@echo Installing the package with the dependencies for CI ...
	uv sync --no-default-groups --group git-ci

# === Source File Checks ===

# black format checking
.PHONY: check.black
check.black:
	@echo Checking code formatting with 'black' ...
	$(UV_RUN) black --check --diff --color $(SRC_DIRS)

# isort import checking
.PHONY: check.isort
check.isort:
	@echo Checking import sorting with 'isort' ...
	$(UV_RUN) isort --check --diff --color $(SRC_DIRS)

# pyright static type checking
.PHONY: check.pyright
check.pyright:
	@echo Checking types statically with 'pyright' ...
	$(UV_RUN) pyright $(SRC_DIRS)

# mypy static type checking
.PHONY: check.mypy
check.mypy:
	@echo Checking types statically with 'mypy' ...
	$(UV_RUN) mypy $(SRC_DIRS)

# pycodestyle style checking
.PHONY: check.pycodestyle
check.pycodestyle:
	@echo Checking code style with 'pycodestyle' ...
	$(UV_RUN) pycodestyle $(SRC_DIRS) --max-line-length=88 --ignore=E203,W503,E704

# ruff lint checking
.PHONY: check.ruff
check.ruff:
	@echo Checking code style with 'ruff' ...
	$(UV_RUN) ruff check $(SRC_DIRS)

# pydoclint docstring checking
.PHONY: check.pydoclint
check.pydoclint:
	@echo Checking docstrings with 'pydoclint' ...
	$(UV_RUN) pydoclint $(SRC_DIRS)

# All checks combined
.PHONY: check
check: check.black check.isort check.pyright check.mypy check.pycodestyle check.ruff check.pydoclint

# === Test Commands ===

# Running a selected test (serial)
.PHONY: test
test:
	@echo Running specific test with pytest ...
	$(UV_RUN) pytest -k "$(TEST)" -x

# Running a selected test (parallel)
.PHONY: test-parallel
test-parallel:
	@echo Running specific test with pytest in parallel ...
	$(UV_RUN) pytest -k "$(TEST)" -n="auto" -x

# Running the tests
.PHONY: tests.nojit
tests.nojit:
	@echo Running the tests with pytest ...
	$(UV_RUN) pytest ./tests -x --no-jit

.PHONY: tests.runtime
tests.runtime:
	@echo Running the tests with pytest ...
	$(UV_RUN) pytest ./tests -x

.PHONY: tests.htmlcov
tests.htmlcov:
	@echo Running the tests with HTML coverage report ...
	$(UV_RUN) pytest --cov=pybandee ./tests --cov-report=html -x --no-jit

.PHONY: tests.xmlcov
tests.xmlcov:
	@echo Running the tests with XML coverage report ...
	$(UV_RUN) pytest --cov=pybandee ./tests --cov-report=xml -x --no-jit

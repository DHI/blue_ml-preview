LIB = blue_ml

dev-install:
	uv venv
    uv pip install -e . 
	uv pip install --group dev

test-install:
	uv venv
    uv pip install -e .
	uv pip install --group test

check: lint typecheck test docs
# removed doctest for now because not priority

build: typecheck test
	python -m build

gitruff:
	uv run ruff format $(LIB) --check

lint:
	uv run ruff check $(LIB)

format:
	uv run ruff check $(LIB) --fix
	uv run ruff format $(LIB)

test:
	uv run pytest --disable-warnings

typecheck:
	uv run mypy $(LIB)/ --config-file pyproject.toml

# doctest:
# 	uv run pytest --doctest-modules $(LIB)

docs: FORCE
	uv run mkdocs build

serve-docs: FORCE
	uv run mkdocs serve

# To generate an HTML coverage report, use:    
#     make coverage
# To generate a terminal coverage report, use: 
#     make coverage REPORT=term
coverage:
	@uv run pytest --cov-report $${REPORT:-html} --cov=$(LIB) tests/

clean:
	python -c "import shutil; shutil.rmtree('dist', ignore_errors=True)"
	python -c "import shutil; shutil.rmtree('htmlcov', ignore_errors=True)"
	python -c "import os; os.remove('.coverage') if os.path.exists('.coverage') else None"

	
	python -c "import shutil; shutil.rmtree('docs/_site', ignore_errors=True)"
	python -c "import os; os.remove('docs/objects.json') if os.path.exists('docs/objects.json') else None"

FORCE:
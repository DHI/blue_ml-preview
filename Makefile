LIB = flowcast

check: lint typecheck test doctest

build: typecheck test
	python -m build

lint:
	ruff check $(LIB)

format:
	ruff check $(LIB) --select I --fix # Sort imports
	ruff format $(LIB)

test:
	pytest -k "test_dense_nn_predict" --disable-warnings

typecheck:
	mypy $(LIB)/ --config-file pyproject.toml

doctest:
	pytest --doctest-modules $(LIB)


# To generate an HTML coverage report, use:    
#     make coverage
# To generate a terminal coverage report, use: 
#     make coverage REPORT=term
coverage:
	@pytest --cov-report $${REPORT:-html} --cov=$(LIB) tests/

clean:
	python -c "import shutil; shutil.rmtree('dist', ignore_errors=True)"
	python -c "import shutil; shutil.rmtree('htmlcov', ignore_errors=True)"
	python -c "import os; os.remove('.coverage') if os.path.exists('.coverage') else None"

	
	python -c "import shutil; shutil.rmtree('docs/_site', ignore_errors=True)"
	python -c "import os; os.remove('docs/objects.json') if os.path.exists('docs/objects.json') else None"

FORCE:
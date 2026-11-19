PY ?= python
PIP ?= $(PY) -m pip

.PHONY: install check test clean

install:
	$(PIP) install -e .

check:
	$(PY) -m compileall -q src scripts tests
	PYTHONPATH=src $(PY) -c "import ggqo; print('ggqo', ggqo.__version__)"

test:
	$(PY) -m unittest discover -s tests -v

clean:
	find . -name '__pycache__' -type d -exec rm -r {} + 2>/dev/null || true
	rm -rf .pytest_cache build dist *.egg-info
PY ?= $(HOME)/venvs/ggqo/bin/python
PIP ?= $(PY) -m pip

.PHONY: install check test

install:
	$(PIP) install -e .

check:
	$(PY) -m compileall -q src scripts tests
	PYTHONPATH=src $(PY) -c "import ggqo; print('ggqo', ggqo.__version__)"

test:
	$(PY) -m unittest discover -s tests -v

PY ?= python

.PHONY: install test e2e lint format demo app experiments

install:      ## editable install with dev tools
	$(PY) -m pip install -e ".[dev]"

lint:         ## ruff lint + format check
	ruff check . && ruff format --check .

format:
	ruff format . && ruff check . --fix

test:         ## unit + Streamlit front-end tests
	$(PY) -m pytest -q

e2e:          ## browser end-to-end tests (needs: playwright install chromium)
	$(PY) -m pytest -m e2e -q

demo:         ## reference benchmark -> results/circle/
	$(PY) -m optics --config configs/circle.yaml

app:          ## interactive front end
	streamlit run app/streamlit_app.py

experiments:  ## all benchmarks, the 180-case sweep and the method comparison (~30 min)
	$(PY) experiments/benchmarks.py && $(PY) experiments/sweep.py && $(PY) experiments/method_comparison.py

# Atalhos do projeto. Use `make PYTHON=python3 <alvo>` se o executável tiver outro nome.
PYTHON ?= python
RESULTS ?= results
FIGURES ?= figures
FAKE ?= results_fake

.PHONY: install test smoke smoke-real plan status analysis analysis-fake clean-smoke

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

test:
	$(PYTHON) -m pytest

# CPU, dataset fake, sem download: todas as técnicas, uma busca de LR curta e as duas variantes da seleção.
smoke:
	$(PYTHON) -m tlsel.cli.smoke --device cpu

# Igual ao smoke, mas nos datasets reais (faz download dos dados e dos pesos do ImageNet).
smoke-real:
	$(PYTHON) -m tlsel.cli.smoke --real

plan:
	$(PYTHON) -m tlsel.cli.plan

status:
	$(PYTHON) -m tlsel.cli.status

analysis:
	$(PYTHON) -m analysis.aggregate --results-root $(RESULTS)
	$(PYTHON) -m analysis.stats --results-root $(RESULTS)
	$(PYTHON) -m analysis.p2_metrics --results-root $(RESULTS)
	$(PYTHON) -m analysis.plots --results-root $(RESULTS) --out $(FIGURES)
	$(PYTHON) -m analysis.errors --results-root $(RESULTS) --out $(FIGURES)

# Resultados fictícios ficam isolados em results_fake/ (inclusive as figuras).
analysis-fake:
	$(PYTHON) -m analysis.make_fake_results --out $(FAKE)
	$(MAKE) analysis RESULTS=$(FAKE) FIGURES=$(FAKE)/figures

clean-smoke:
	$(PYTHON) -c "import shutil; shutil.rmtree('results_smoke', ignore_errors=True)"

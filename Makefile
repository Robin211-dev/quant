# Alle Tool-Caches projektlokal: nichts im Home-Verzeichnis anlegen
PROJECT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
export UV_CACHE_DIR        := $(PROJECT)/.cache/uv
export UV_PYTHON_INSTALL_DIR := $(PROJECT)/.cache/uv-python
export UV_PYTHON_PREFERENCE := only-managed
export UV_PYTHON_BIN_DIR   := $(PROJECT)/.cache/uv-python-bin
export UV_PYTHON_INSTALL_BIN := 0
export UV_TOOL_DIR         := $(PROJECT)/.cache/uv-tools
export UV_TOOL_BIN_DIR     := $(PROJECT)/.cache/uv-tools-bin
export PIP_CACHE_DIR       := $(PROJECT)/.cache/pip
export XDG_CACHE_HOME      := $(PROJECT)/.cache
export NUMBA_CACHE_DIR     := $(PROJECT)/.cache/numba
export MPLCONFIGDIR        := $(PROJECT)/.cache/mpl
export JUPYTER_CONFIG_DIR  := $(PROJECT)/.cache/jupyter/config
export JUPYTER_DATA_DIR    := $(PROJECT)/.cache/jupyter/data
export JUPYTER_RUNTIME_DIR := $(PROJECT)/.cache/jupyter/runtime
export IPYTHONDIR          := $(PROJECT)/.cache/ipython
export HF_HOME             := $(PROJECT)/.cache/hf
export PYTHONHASHSEED      := 0

UV   ?= $(PROJECT)/bin/uv
RUN  := $(UV) run --frozen
NICE := nice -n 19

.PHONY: help bootstrap sync lock test test-all lint fmt data data-offline update \
        report-quality report-baselines report-ml clean-derived app

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk -F':.*?## ' '{printf "  %-18s %s\n", $$1, $$2}'

bootstrap: ## uv projektlokal installieren (.cache/tools), nichts außerhalb
	$(UV) --version

sync: bootstrap ## venv exakt aus uv.lock erzeugen (inkl. Python 3.13)
	$(UV) python install 3.13
	$(UV) sync --frozen

lock: ## Abhängigkeiten neu auflösen (bewusst, mit Commit)
	$(UV) lock

test: ## Tests ohne Netzwerk
	$(RUN) pytest -m "not network"

test-all: ## alle Tests inkl. Netzwerk
	$(RUN) pytest

lint: ## ruff check + Formatprüfung
	$(RUN) ruff check src tests
	$(RUN) ruff format --check src tests

fmt: ## Code formatieren
	$(RUN) ruff format src tests
	$(RUN) ruff check --fix src tests

data: ## Universum laden/aktualisieren (Netz, ratenbegrenzt) und processed/ bauen
	$(NICE) $(RUN) quant data fetch
	$(NICE) $(RUN) quant data build

data-offline: ## processed/ nur aus Rohdaten-Cache neu bauen
	$(NICE) $(RUN) quant data build

update: data report-quality ## nächtliches Update (systemd-Timer ruft das auf), inkl. Regel-Bots
	$(NICE) $(RUN) quant rules bot --all

report-quality: ## Datenqualitätsbericht
	$(NICE) $(RUN) quant report quality

report-baselines: ## M3-Bericht
	$(NICE) $(RUN) quant report baselines

report-ml: ## M4-Bericht
	$(NICE) $(RUN) quant report ml

app: ## lokale App (Streamlit, nur 127.0.0.1:8501, HOME projektlokal)
	mkdir -p $(PROJECT)/.cache/home
	HOME=$(PROJECT)/.cache/home $(UV) run --frozen streamlit run src/quant/app/main.py

clean-derived: ## abgeleitete Daten löschen (Rohdaten bleiben)
	rm -rf data/processed/*

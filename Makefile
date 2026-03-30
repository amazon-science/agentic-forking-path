REPO_ROOT := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
SCRIPTS  := $(REPO_ROOT)/scripts/pipeline

include $(REPO_ROOT)/config.env
export

PYTHON ?= python

.PHONY: all prepare run collect decisions plot taxonomy meta status clean

all: run collect decisions plot taxonomy meta

prepare:
	$(PYTHON) $(SCRIPTS)/prepare.py

run: prepare
	bash $(REPO_ROOT)/run.sh

collect:
	$(PYTHON) $(SCRIPTS)/collect.py

decisions:
	$(PYTHON) $(SCRIPTS)/decisions.py

plot:
	$(PYTHON) $(SCRIPTS)/plot.py

taxonomy:
	$(PYTHON) $(SCRIPTS)/taxonomy.py

meta:
	$(PYTHON) $(SCRIPTS)/meta_quantitative.py

status:
	@if [ -f $(REPO_ROOT)/.generated/run_id.txt ]; then \
		RUN_ID=$$(cat $(REPO_ROOT)/.generated/run_id.txt | tr -d '[:space:]'); \
		RUN_DIR=$(REPO_ROOT)/runs/$$RUN_ID; \
		echo "Run ID: $$RUN_ID"; \
		echo "Run dir: $$RUN_DIR"; \
		echo ""; \
		echo "=== Eval logs ==="; \
		for model_dir in $$RUN_DIR/logs/*/; do \
			model=$$(basename "$$model_dir"); \
			for persona_dir in "$$model_dir"*/; do \
				persona=$$(basename "$$persona_dir"); \
				count=$$(ls "$$persona_dir"*.eval 2>/dev/null | wc -l); \
				echo "  $$model / $$persona: $$count eval file(s)"; \
			done; \
		done; \
		echo ""; \
		echo "=== Artifacts ==="; \
		[ -f $$RUN_DIR/results.csv ] && echo "  results.csv: $$(wc -l < $$RUN_DIR/results.csv) lines" || echo "  results.csv: not yet generated"; \
		[ -d $$RUN_DIR/figures ] && echo "  figures/: $$(find $$RUN_DIR/figures -name '*.png' | wc -l) plots" || echo "  figures/: not yet generated"; \
		[ -d $$RUN_DIR/meta_analysis ] && echo "  meta_analysis/: $$(ls $$RUN_DIR/meta_analysis/*.txt 2>/dev/null | wc -l) summaries" || echo "  meta_analysis/: not yet generated"; \
	else \
		echo "No active run. Run 'make prepare' first."; \
	fi

clean:
	rm -rf $(REPO_ROOT)/.generated

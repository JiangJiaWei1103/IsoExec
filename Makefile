DIST_DIR ?= dist
BUILD_DIR ?= build
RELEASE_TAG ?=

.PHONY: build
build: ## Build committed HEAD into new directories; no GPU/Torch required
	python3 scripts/build_package.py --out "$(DIST_DIR)" --source "$(BUILD_DIR)/src" $(if $(RELEASE_TAG),--tag "$(RELEASE_TAG)",)

DIST_DIR ?= dist
BUILD_DIR ?= build
RELEASE_TAG ?=

CHECK_PYTHON ?= python3

.PHONY: build check-wheel check-public-api
build: ## Build committed HEAD into new directories; no GPU/Torch required
	python3 scripts/build_package.py --out "$(DIST_DIR)" --source "$(BUILD_DIR)/src" $(if $(RELEASE_TAG),--tag "$(RELEASE_TAG)",)

check-wheel: ## Check package files, installation and import isoexec (no Torch needed)
	"$(CHECK_PYTHON)" scripts/check_wheel.py $(DIST_DIR)/isoexec-*.whl --source "$(BUILD_DIR)/src"

check-public-api: ## Test exported functions and meta model construction (requires Torch)
	"$(CHECK_PYTHON)" scripts/check_wheel.py $(DIST_DIR)/isoexec-*.whl --public-api

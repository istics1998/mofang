PORT ?= 8000
PROJECT ?= bimanual-rubik
SITE_DIR ?= .pages-site
WRANGLER ?= npx wrangler

.DEFAULT_GOAL := help

.PHONY: help test lint build preview deploy
help: ## List the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-8s %s\n", $$1, $$2}'

test: ## Run the tests
	uv run pytest -q

lint: ## Lint the code
	uv run ruff check src tests tools

build: ## Package the gallery (web/ + web/data) into $(SITE_DIR); no upload
	uv run python tools/build_site.py "$(SITE_DIR)"

preview: build ## Serve exactly what deploy uploads at http://localhost:$(PORT)
	python3 -m http.server $(PORT) --bind 127.0.0.1 --directory "$(SITE_DIR)"

deploy: build ## Upload $(SITE_DIR) to Cloudflare Pages (override: make deploy PROJECT=name)
	$(WRANGLER) pages deploy "$(SITE_DIR)" --project-name="$(PROJECT)"

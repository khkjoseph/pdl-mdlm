.PHONY: test demo site

test:
	python -m pytest -q

demo:
	python -m mdlm_rethink.cli demo --out results/demo
	python scripts/publish_demo_to_site.py

site:
	./scripts/serve_site.sh

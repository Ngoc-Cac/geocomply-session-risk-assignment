.PHONY: demo library-setup

demo:
	sh scripts/check-deps.sh demo
	sh scripts/setup-demo-env.sh
	sh scripts/demo.sh
	cd demo_api && docker compose -f compose.yml -f compose.replay.yml exec -T replay python - < ../scripts/replay-demo.py

library-setup:
	sh scripts/check-deps.sh library
	uv sync --locked

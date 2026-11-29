.PHONY: install train lint format test check build up down

install:
	uv sync

train:
	uv run python -m mini_mlops.main

lint:
	uv run ruff check . --fix

format:
	uv run ruff format .

test:
	uv run pytest -v

check: lint format

build:
	docker compose build

up:
	docker compose up -d

down:
	docker compose down
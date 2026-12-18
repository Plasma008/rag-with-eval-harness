.PHONY: up down dev ingest eval install

up:
	docker-compose up -d

down:
	docker-compose down

dev:
	uvicorn src.rag.api.main:app --reload --port 8000

install:
	pip install -e ".[dev]"

ingest:
	python scripts/ingest.py data/sample_docs/

eval:
	python eval/run_eval.py

logs:
	docker-compose logs -f app

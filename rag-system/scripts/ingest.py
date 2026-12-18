#!/usr/bin/env python3
"""Ingest documents into the RAG system.

Usage:
    python scripts/ingest.py data/sample_docs/
    python scripts/ingest.py path/to/file.md
    python scripts/ingest.py data/ --clear   # wipe and re-ingest
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag.config import Settings
from src.rag.db import get_conn, init_db
from src.rag.ingestion.pipeline import IngestionPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="File or directory to ingest")
    parser.add_argument("--clear", action="store_true", help="Clear existing documents first")
    args = parser.parse_args()

    settings = Settings()
    conn = get_conn(settings.postgres_url)
    init_db(conn)

    pipeline = IngestionPipeline(conn, settings)

    if args.clear:
        pipeline.clear()
        print("Cleared existing documents.")

    target = Path(args.path)
    files = (
        list(target.glob("**/*.md")) + list(target.glob("**/*.txt"))
        if target.is_dir()
        else [target]
    )

    if not files:
        print(f"No .md or .txt files found in {target}")
        sys.exit(1)

    print(f"Ingesting {len(files)} file(s)...")
    total = 0
    for f in files:
        count = pipeline.ingest_file(str(f))
        print(f"  {f.name:40s}  {count:4d} chunks")
        total += count

    print(f"\nTotal: {total} chunks ingested.")
    conn.close()


if __name__ == "__main__":
    main()

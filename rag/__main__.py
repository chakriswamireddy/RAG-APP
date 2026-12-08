from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from rag.config import DEFAULT_TOP_K, Settings, validate_question, validate_top_k
from rag.errors import RagError
from rag.ingest import ingest
from rag.query import query as ask_question


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rag",
        description="Index local documents and answer questions with citations.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ingest_parser = commands.add_parser("ingest", help="Index documents from a directory.")
    ingest_parser.add_argument("--path", type=Path, required=True, help="Directory to index.")

    query_parser = commands.add_parser("query", help="Ask a question about the indexed documents.")
    query_parser.add_argument("question", help="Question to answer using the indexed documents.")
    query_parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K, help=f"Maximum chunks to retrieve (default: {DEFAULT_TOP_K})."
    )

    args = parser.parse_args(argv)
    if args.command == "query":
        try:
            args.question = validate_question(args.question)
            args.top_k = validate_top_k(args.top_k)
        except ValueError as error:
            query_parser.error(str(error))

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        settings = Settings.from_env()
        if args.command == "ingest":
            result = ingest(args.path, settings)
            print(f"{result.outcome}: {result.files} files, {result.chunks} chunks")
        else:
            print(ask_question(args.question, settings, args.top_k).render())
    except (OSError, ValueError, RagError) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

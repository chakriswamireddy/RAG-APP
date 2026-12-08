from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock, Timeout

from rag.config import Settings
from rag.documents import PROCESSING_VERSION, canonical_sha256, chunks_for, discover_sources
from rag.embeddings import FORMAT_VERSION, embed_chunks
from rag.errors import RagError
from rag.store import FINGERPRINT_KEY, compatible_row_count, connect, find_table, publish


@dataclass(frozen=True)
class IngestResult:
    outcome: str
    files: int
    chunks: int


def ingest(path: Path, settings: Settings) -> IngestResult:
    db_dir = settings.db_dir
    db_dir.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(db_dir / ".ingest.lock", timeout=5):
            sources = discover_sources(path, index_dir=db_dir)
            fingerprint = canonical_sha256([
                [(source.path, source.file_sha256) for source in sources],
                settings.embedding_model, settings.embedding_dimensions, FORMAT_VERSION, PROCESSING_VERSION,
            ])
            db = connect(settings)
            existing = find_table(db)
            if existing is not None:
                row_count = compatible_row_count(existing, settings)
                if row_count and existing.schema.metadata.get(FINGERPRINT_KEY) == fingerprint.encode():
                    return IngestResult("unchanged", len(sources), row_count)

            chunks = [chunk for source in sources for chunk in chunks_for(source)]
            if not chunks:
                raise RagError("No indexable document text was found.")
            with settings.create_gemini_client() as client:
                vectors = embed_chunks(client, settings, [chunk.text for chunk in chunks])
            publish(db, settings, chunks, vectors, fingerprint, replace=existing is not None)
            return IngestResult("indexed", len(sources), len(chunks))
    except Timeout:
        raise RagError(f"Index is busy at {db_dir}. Retry after the active ingestion finishes.") from None

from dataclasses import asdict, dataclass

import lancedb
from lancedb.db import LanceDBConnection
from lancedb.table import LanceTable
import pyarrow as pa

from rag.config import Settings
from rag.documents import Chunk
from rag.embeddings import FORMAT_VERSION
from rag.errors import RagError


TABLE_NAME = "chunks"
SCHEMA_VERSION = "1"
FINGERPRINT_KEY = b"corpus_sha256"


@dataclass(frozen=True)
class Match:
    chunk_id: str
    source_path: str
    page: int | None
    chunk_number: int
    text: str
    distance: float


def index_schema(settings: Settings) -> pa.Schema:
    return pa.schema(
        [
            pa.field("chunk_id", pa.string(), nullable=False),
            pa.field("source_path", pa.string(), nullable=False),
            pa.field("file_sha256", pa.string(), nullable=False),
            pa.field("page", pa.int32()),
            pa.field("chunk_number", pa.int32(), nullable=False),
            pa.field("char_start", pa.int64(), nullable=False),
            pa.field("char_end", pa.int64(), nullable=False),
            pa.field("text", pa.string(), nullable=False),
            pa.field("vector", pa.list_(pa.float32(), settings.embedding_dimensions), nullable=False),
        ],
        metadata={
            b"rag_schema_version": SCHEMA_VERSION.encode(),
            b"embedding_model": settings.embedding_model.encode(),
            b"embedding_format_version": FORMAT_VERSION.encode(),
        },
    )


def connect(settings: Settings) -> LanceDBConnection:
    try:
        return lancedb.connect(settings.db_dir)
    except Exception as error:
        raise RagError(f"Cannot open LanceDB at {settings.db_dir} ({type(error).__name__}).") from None


def find_table(db: LanceDBConnection) -> LanceTable | None:
    try:
        names = db.list_tables().tables
        return db.open_table(TABLE_NAME) if TABLE_NAME in names else None
    except Exception as error:
        raise RagError(f"Cannot read the LanceDB index ({type(error).__name__}).") from None


def compatible_row_count(table: LanceTable, settings: Settings) -> int | None:
    try:
        expected = index_schema(settings)
        actual = table.schema
        metadata = actual.metadata or {}
        if not actual.equals(expected, check_metadata=False) or any(
            metadata.get(key) != value for key, value in expected.metadata.items()
        ):
            return None
        return table.count_rows()
    except Exception as error:
        raise RagError(f"Cannot inspect the LanceDB index ({type(error).__name__}).") from None


def open_index(settings: Settings) -> LanceTable:
    table = find_table(connect(settings)) if settings.db_dir.exists() else None
    if table is None:
        raise RagError(f"No index found in {settings.db_dir}. Run ingest --path DIRECTORY first.")
    row_count = compatible_row_count(table, settings)
    if row_count is None:
        raise RagError("Index schema or embedding configuration is incompatible. Re-ingest the original corpus.")
    if not row_count:
        raise RagError("The index is empty. Re-ingest a directory containing documents.")
    return table


def publish(
    db: LanceDBConnection,
    settings: Settings,
    chunks: list[Chunk],
    vectors: list[list[float]],
    fingerprint: str,
    *,
    replace: bool,
) -> None:
    if not chunks or len(chunks) != len(vectors):
        raise RagError("Cannot publish an empty or incomplete index.")
    schema = index_schema(settings)
    schema = schema.with_metadata({**schema.metadata, FINGERPRINT_KEY: fingerprint.encode()})
    rows = [dict(asdict(chunk), vector=vector) for chunk, vector in zip(chunks, vectors, strict=True)]
    try:
        data = pa.Table.from_pylist(rows, schema=schema)
        db.create_table(TABLE_NAME, data=data, mode="overwrite" if replace else "create")
        latest = db.open_table(TABLE_NAME)
        if latest.count_rows() != len(chunks) or latest.schema.metadata.get(FINGERPRINT_KEY) != fingerprint.encode():
            raise RagError("LanceDB published an unexpected index version. Inspect the active index before retrying.")
    except RagError:
        raise
    except Exception as error:
        raise RagError(
            f"Could not publish the LanceDB index ({type(error).__name__}). Inspect the active index before retrying."
        ) from None


def nearest_chunks(table: LanceTable, vector: list[float], top_k: int) -> list[Match]:
    try:
        rows = (
            table.search(vector, vector_column_name="vector")
            .distance_type("cosine")
            .select(["chunk_id", "source_path", "page", "chunk_number", "text", "_distance"])
            .limit(min(top_k, table.count_rows()))
            .to_list()
        )
        return [
            Match(row["chunk_id"], row["source_path"], row["page"], row["chunk_number"], row["text"], row["_distance"])
            for row in rows
        ]
    except Exception as error:
        raise RagError(f"LanceDB cosine search failed ({type(error).__name__}).") from None

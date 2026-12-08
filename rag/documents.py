from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import logging
from pathlib import Path
import re
import unicodedata

from pypdf import PdfReader

from rag.errors import RagError


LOGGER = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
PROCESSING_VERSION = "1"
CHUNK_SIZE = 1_200
OVERLAP = 200


@dataclass(frozen=True)
class Source:
    path: str
    data: bytes
    file_sha256: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_path: str
    file_sha256: str
    page: int | None
    chunk_number: int
    char_start: int
    char_end: int
    text: str


def canonical_sha256(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


def discover_sources(root: Path, index_dir: Path | None = None) -> list[Source]:
    root = root.resolve()
    if not root.is_dir():
        raise RagError(f"Document directory does not exist: {root}")
    if index_dir is not None and root.is_relative_to(index_dir):
        raise RagError("Choose a document directory outside the LanceDB directory.")

    def raise_walk_error(error: OSError) -> None:
        raise error

    paths: list[Path] = []
    try:
        for directory, subdirs, files in root.walk(on_error=raise_walk_error):
            subdirs[:] = [
                name for name in subdirs
                if not (directory / name).is_symlink()
                and not (directory / name).is_junction()
                and directory / name != index_dir
            ]
            for name in files:
                path = directory / name
                if path.suffix.lower() in SUPPORTED_EXTENSIONS and not path.is_symlink() and path.is_file():
                    paths.append(path)
    except OSError as error:
        raise RagError(f"Cannot scan document directory {root}: {error}") from None

    if not paths:
        raise RagError(f"No supported documents found in {root}. Use PDF, TXT, or Markdown files.")

    sources = []
    for path in sorted(paths, key=lambda candidate: candidate.relative_to(root).as_posix()):
        try:
            data = path.read_bytes()
        except OSError as error:
            raise RagError(f"Cannot read document {path}: {error}") from None
        sources.append(Source(path.relative_to(root).as_posix(), data, sha256(data).hexdigest()))
    return sources


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    lines = (re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_text(source: Source) -> list[tuple[int | None, str]]:
    units: list[tuple[int | None, str]] = []
    if Path(source.path).suffix.lower() == ".pdf":
        try:
            reader = PdfReader(BytesIO(source.data))
            if reader.is_encrypted:
                raise RagError(f"PDF is encrypted: {source.path}")
            for page_number, page in enumerate(reader.pages, start=1):
                text = normalize_text(page.extract_text() or "")
                if text:
                    units.append((page_number, text))
                else:
                    LOGGER.warning("Skipping PDF page %d with no extractable text: %s", page_number, source.path)
        except RagError:
            raise
        except Exception as error:
            raise RagError(f"Cannot extract PDF {source.path} ({type(error).__name__}).") from None
    else:
        try:
            text = normalize_text(source.data.decode("utf-8-sig"))
        except UnicodeDecodeError:
            raise RagError(f"Document is not valid UTF-8: {source.path}") from None
        if text:
            units.append((None, text))
    if not units:
        raise RagError(f"Document has no extractable text: {source.path}")
    return units


def chunk_spans(text: str) -> Iterator[tuple[int, int]]:
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            search_start = end - OVERLAP
            tail = text[search_start:end]
            paragraph = tail.rfind("\n\n")
            sentences = list(re.finditer(r"[.!?](?=\s)", tail))
            spaces = list(re.finditer(r"\s", tail))
            if paragraph >= 0:
                end = search_start + paragraph + 2
            elif sentences:
                end = search_start + sentences[-1].end()
            elif spaces:
                end = search_start + spaces[-1].end()
        yield start, end
        if end == len(text):
            break
        start = end - OVERLAP
        boundary = re.search(r"\s+", text[start:start + 40])
        if boundary:
            start += boundary.end()


def chunks_for(source: Source) -> Iterator[Chunk]:
    for page, text in extract_text(source):
        for chunk_number, (start, end) in enumerate(chunk_spans(text), start=1):
            identity = [source.path, source.file_sha256, page, start, end, PROCESSING_VERSION]
            yield Chunk(
                canonical_sha256(identity), source.path, source.file_sha256,
                page, chunk_number, start, end, text[start:end],
            )

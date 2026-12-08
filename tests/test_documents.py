from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rag.documents import CHUNK_SIZE, Source, chunk_spans, chunks_for, discover_sources, extract_text, normalize_text
from rag.errors import RagError


FIXTURES = Path(__file__).parent / "fixtures" / "corpus"


class DocumentTests(unittest.TestCase):
    def test_discovery_sorts_relative_paths_and_excludes_index_and_unsupported_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "nested").mkdir()
            (root / "index").mkdir()
            (root / "index" / "internal.txt").write_text("excluded", encoding="utf-8")
            (root / "nested" / "x.MD").write_bytes(b"same text")
            (root / "a.TXT").write_bytes(b"same text")
            (root / "image.png").touch()
            sources = discover_sources(root, root / "index")
            self.assertEqual([source.path for source in sources], ["a.TXT", "nested/x.MD"])
            self.assertEqual(sources[0].file_sha256, sha256(b"same text").hexdigest())
            self.assertNotEqual(next(chunks_for(sources[0])).chunk_id, next(chunks_for(sources[1])).chunk_id)

    def test_missing_and_empty_inputs_are_distinct(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(RagError, "does not exist"):
                discover_sources(root / "missing")
            with self.assertRaisesRegex(RagError, "No supported documents"):
                discover_sources(root)

    def test_text_normalization_and_invalid_input(self):
        source = Source("unicode.md", "\ufeff  cafe\u0301  \r\n\r\n\r\n new\tword  ".encode("utf-8"), "hash")
        self.assertEqual(extract_text(source), [(None, "café\n\nnew word")])
        self.assertEqual(normalize_text("  paragraph\rline  "), "paragraph\nline")
        with self.assertRaisesRegex(RagError, "bad.txt"):
            extract_text(Source("bad.txt", b"\xff", "hash"))
        with self.assertRaisesRegex(RagError, "no extractable text"):
            extract_text(Source("blank.md", b" \n", "hash"))

    def test_pdf_uses_physical_page_numbers_when_a_page_is_empty(self):
        stub = SimpleNamespace(is_encrypted=False, pages=[
            SimpleNamespace(extract_text=lambda: ""),
            SimpleNamespace(extract_text=lambda: "Visit the South Gate."),
        ])
        with patch("rag.documents.PdfReader", return_value=stub), self.assertLogs("rag.documents", "WARNING") as logs:
            self.assertEqual(extract_text(Source("visitor.pdf", b"", "hash")), [(2, "Visit the South Gate.")])
        self.assertIn("Skipping PDF page 1", logs.output[0])

    def test_pdf_fixture_preserves_pages_and_uses_page_local_chunks(self):
        pdf = next(source for source in discover_sources(FIXTURES) if source.path == "visitor-policy.pdf")
        chunks = list(chunks_for(pdf))
        self.assertEqual([(chunk.page, chunk.chunk_number) for chunk in chunks], [(1, 1), (2, 1)])
        self.assertIn("15 minutes", chunks[1].text)
        self.assertNotIn("North Annex", chunks[1].text)

    def test_chunks_advance_cover_source_and_keep_stable_offsets(self):
        for text in ["short", "A sentence with a few words. " * 110, "X" * 3_100]:
            with self.subTest(length=len(text)):
                spans = list(chunk_spans(text))
                self.assertEqual((spans[0][0], spans[-1][1]), (0, len(text)))
                self.assertTrue(all(0 < end - start <= CHUNK_SIZE for start, end in spans))
                for (start, end), (next_start, next_end) in zip(spans, spans[1:]):
                    self.assertTrue(start < next_start < end < next_end)
                source = Source("long.txt", text.encode(), "hash")
                chunks = list(chunks_for(source))
                self.assertEqual(chunks, list(chunks_for(source)))
                normalized = normalize_text(text)
                for chunk in chunks:
                    self.assertEqual(chunk.text, normalized[chunk.char_start:chunk.char_end])

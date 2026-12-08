from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from filelock import FileLock

from rag.config import Settings
from rag.errors import RagError
from rag.ingest import ingest
from rag.store import TABLE_NAME, connect, index_schema, nearest_chunks, open_index


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name).resolve()
        self.corpus = root / "corpus"
        self.corpus.mkdir()
        self.settings = Settings(root / "index", "fixture-key", embedding_dimensions=2)
        self.write("alpha.txt", "Alpha has four red crates.")
        self.write("beta.md", "Beta has seven blue crates.")
        self.client_patch = patch.object(Settings, "create_gemini_client", return_value=MagicMock())
        self.client = self.client_patch.start()
        self.addCleanup(self.client_patch.stop)
        self.embedding_patch = patch("rag.ingest.embed_chunks", side_effect=self.vectors)
        self.embed = self.embedding_patch.start()
        self.addCleanup(self.embedding_patch.stop)

    def write(self, name, contents):
        (self.corpus / name).write_text(contents, encoding="utf-8")

    def vectors(self, client, settings, texts):
        return [[1.0, 0.0] if text.startswith("Alpha") else [0.0, 1.0] for text in texts]

    def test_reopen_and_query_expected_cosine_neighbor(self):
        result = ingest(self.corpus, self.settings)
        self.assertEqual((result.outcome, result.files, result.chunks), ("indexed", 2, 2))
        table = open_index(self.settings)
        matches = nearest_chunks(table, [1.0, 0.0], 8)
        self.assertEqual([hit.source_path for hit in matches], ["alpha.txt", "beta.md"])
        self.assertEqual((matches[0].page, matches[0].chunk_number, matches[0].distance), (None, 1, 0.0))
        self.assertEqual(len(nearest_chunks(table, [1.0, 0.0], 1)), 1)

    def test_repeat_skips_model_and_keeps_version_then_change_replaces_rows(self):
        ingest(self.corpus, self.settings)
        first_version = open_index(self.settings).version
        self.embed.reset_mock()
        self.client.reset_mock()
        self.assertEqual(ingest(self.corpus, self.settings).outcome, "unchanged")
        self.embed.assert_not_called()
        self.client.assert_not_called()
        self.assertEqual(open_index(self.settings).version, first_version)

        (self.corpus / "beta.md").unlink()
        self.write("alpha.txt", "Alpha has six red crates.")
        self.assertEqual(ingest(self.corpus, self.settings).chunks, 1)
        table = open_index(self.settings)
        self.assertGreater(table.version, first_version)
        [match] = nearest_chunks(table, [1.0, 0.0], 8)
        self.assertEqual(match.text, "Alpha has six red crates.")

    def test_bad_file_or_embedding_failure_preserves_previous_version(self):
        ingest(self.corpus, self.settings)
        version = open_index(self.settings).version
        self.write("alpha.txt", " ")
        with self.assertRaisesRegex(RagError, "no extractable text"):
            ingest(self.corpus, self.settings)
        self.write("alpha.txt", "Alpha has new content.")
        self.embed.side_effect = RagError("fixture embedding failure")
        with self.assertRaisesRegex(RagError, "fixture embedding failure"):
            ingest(self.corpus, self.settings)
        table = open_index(self.settings)
        self.assertEqual(table.version, version)
        self.assertEqual(nearest_chunks(table, [1.0, 0.0], 1)[0].text, "Alpha has four red crates.")

    def test_rejects_missing_empty_and_incompatible_indexes(self):
        with self.assertRaisesRegex(RagError, "No index found"):
            open_index(self.settings)
        self.assertFalse(self.settings.db_dir.exists())
        connect(self.settings).create_table(TABLE_NAME, schema=index_schema(self.settings))
        with self.assertRaisesRegex(RagError, "index is empty"):
            open_index(self.settings)
        ingest(self.corpus, self.settings)
        with self.assertRaisesRegex(RagError, "Re-ingest"):
            open_index(replace(self.settings, embedding_model="different-model"))

    def test_ingest_times_out_behind_an_active_writer(self):
        self.settings.db_dir.mkdir()
        with FileLock(self.settings.db_dir / ".ingest.lock"), patch(
            "rag.ingest.FileLock", side_effect=lambda path, timeout: FileLock(path, timeout=0)
        ):
            with self.assertRaisesRegex(RagError, "Index is busy"):
                ingest(self.corpus, self.settings)
        self.client.assert_not_called()

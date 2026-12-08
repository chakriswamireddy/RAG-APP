from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from google.genai.errors import APIError

from rag.config import Settings
from rag.embeddings import embed_chunks, embed_question
from rag.errors import RagError


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(Path("unused"), "fixture-key", embedding_dimensions=2)
        self.client = Mock()

    def test_uses_one_content_per_chunk_and_keeps_batch_order(self):
        self.client.models.embed_content.side_effect = lambda **kwargs: SimpleNamespace(embeddings=[
            SimpleNamespace(values=[float(content.parts[0].text.rsplit(" ", 1)[1]) + 1, 1.0])
            for content in kwargs["contents"]
        ])
        vectors = embed_chunks(self.client, self.settings, [f"chunk {i}" for i in range(33)])
        calls = self.client.models.embed_content.call_args_list
        self.assertEqual([len(call.kwargs["contents"]) for call in calls], [32, 1])
        self.assertEqual(calls[0].kwargs["contents"][0].parts[0].text, "title: none | text: chunk 0")
        self.assertEqual(calls[0].kwargs["config"].output_dimensionality, 2)
        self.assertEqual(vectors, [[float(i) + 1, 1.0] for i in range(33)])

    def test_uses_question_answering_format(self):
        self.client.models.embed_content.return_value = SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])
        self.assertEqual(embed_question(self.client, self.settings, "When?"), [1.0, 0.0])
        content, = self.client.models.embed_content.call_args.kwargs["contents"]
        self.assertEqual(content.parts[0].text, "task: question answering | query: When?")

    def test_invalid_vectors_stop_indexing(self):
        for embeddings, message in [
            ([], "0 embeddings"),
            ([SimpleNamespace(values=[1.0])], "invalid embedding"),
            ([SimpleNamespace(values=[0.0, 0.0])], "invalid embedding"),
            ([SimpleNamespace(values=[float("nan"), 1.0])], "invalid embedding"),
        ]:
            with self.subTest(message=message):
                self.client.models.embed_content.return_value = SimpleNamespace(embeddings=embeddings)
                with self.assertRaisesRegex(RagError, message):
                    embed_question(self.client, self.settings, "When?")

    def test_provider_error_omits_provider_body_and_hints_at_quota(self):
        self.client.models.embed_content.side_effect = APIError(429, {"message": "private fixture-key"})
        with self.assertRaisesRegex(RagError, "HTTP 429.*quota") as error:
            embed_question(self.client, self.settings, "private input")
        self.assertNotIn("private", str(error.exception))

    def test_rate_limit_retries_only_the_affected_batch_after_the_advised_delay(self):
        response = Mock(headers={})
        response.json.return_value = {"error": {"details": [
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "21s"}
        ]}}
        first = SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])] * 32)
        last = SimpleNamespace(embeddings=[SimpleNamespace(values=[0.0, 1.0])])
        self.client.models.embed_content.side_effect = [first, APIError(429, {}, response), last]
        with patch("rag.embeddings.sleep") as wait, self.assertLogs("rag.embeddings", "WARNING"):
            self.assertEqual(embed_chunks(self.client, self.settings, ["sample"] * 33), [[1.0, 0.0]] * 32 + [[0.0, 1.0]])
        wait.assert_called_once_with(22)
        self.assertEqual([len(call.kwargs["contents"]) for call in self.client.models.embed_content.call_args_list], [32, 1, 1])

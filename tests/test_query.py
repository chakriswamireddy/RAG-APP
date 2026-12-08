from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from google.genai.types import FinishReason

from rag.__main__ import main
from rag.config import Settings
from rag.errors import RagError
from rag.query import FALLBACK, Claim, Evidence, RagAnswer, answer_from_matches, query, validate_answer
from rag.store import Match


VENTURE_HOURS = "Harbor Workshop reservations may be canceled up to 48 hours before the start time."
SOUTH_GATE = "South Gate visitors must arrive 15 minutes before the scheduled tour."


def generation(answer, finish_reason=FinishReason.STOP):
    return SimpleNamespace(candidates=[SimpleNamespace(finish_reason=finish_reason)], text=answer.model_dump_json())


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.matches = [
            Match("harbor-id", "harbor.txt", None, 1, VENTURE_HOURS, 0.01),
            Match("gate-id", "visitor-policy.pdf", 2, 1, SOUTH_GATE, 0.1),
        ]
        self.sources = {"S1": self.matches[0], "S2": self.matches[1]}
        self.settings = Settings(Path("unused"), "fixture-key", embedding_dimensions=2)
        self.client = Mock()

    def answer(self, claim="Cancel up to 48 hours before start.", source="S1", quote=VENTURE_HOURS):
        return RagAnswer(status="answered", claims=[Claim(text=claim, evidence=[Evidence(source_id=source, quote=quote)])], missing=[])

    def test_generation_serializes_exact_evidence_and_renders_text_citation(self):
        self.client.models.generate_content.return_value = generation(self.answer())
        result = answer_from_matches(self.client, self.settings, 'What is the "window"?', self.matches)
        request = self.client.models.generate_content.call_args.kwargs
        excerpt = json.loads(request["contents"])["excerpts"][0]
        self.assertEqual(excerpt, {"id": "S1", "text": VENTURE_HOURS})
        self.assertIn("untrusted data", request["config"].system_instruction)
        self.assertIn("[S1] harbor.txt, chunk 1 (ID: harbor-id)", result.render())
        self.assertIn(f'"{VENTURE_HOURS}"', result.render())
        self.assertNotIn("[S2]", result.render())

    def test_partial_pdf_citation_and_insufficient_answer(self):
        partial = self.answer(claim="Arrive 15 minutes before the tour.", source="S2", quote=SOUTH_GATE)
        partial.status = "partial"
        partial.missing = ["the late-arrival fee"]
        self.client.models.generate_content.return_value = generation(partial)
        rendered = answer_from_matches(self.client, self.settings, "Arrival and fee?", self.matches).render()
        self.assertIn("Could not establish: the late-arrival fee", rendered)
        self.assertIn("visitor-policy.pdf, p. 2, chunk 1", rendered)

        insufficient = RagAnswer(status="insufficient", claims=[], missing=[])
        self.client.models.generate_content.return_value = generation(insufficient)
        self.assertEqual(answer_from_matches(self.client, self.settings, "Password?", self.matches).render(), FALLBACK)

    def test_multiple_sources_preserve_claim_attribution(self):
        answer = self.answer()
        answer.claims.append(Claim(text="Arrive 15 minutes before the tour.", evidence=[Evidence(source_id="S2", quote=SOUTH_GATE)]))
        self.client.models.generate_content.return_value = generation(answer)
        lines = answer_from_matches(self.client, self.settings, "Both policies?", self.matches).render().splitlines()
        self.assertTrue(lines[0].endswith("[S1]"))
        self.assertTrue(lines[1].endswith("[S2]"))

    def test_invalid_claims_never_render(self):
        missing_evidence = self.answer()
        missing_evidence.claims[0].evidence = []
        inconsistent_status = self.answer()
        inconsistent_status.status = "insufficient"
        for answer, expected in [
            (self.answer(source="S99"), "unknown source"),
            (self.answer(source="S2"), "quote that does not match"),
            (self.answer(quote=" "), "quote that does not match"),
            (self.answer(claim="48 hours [S3]"), "unverified citation"),
            (missing_evidence, "without evidence"),
            (inconsistent_status, "inconsistent answer status"),
        ]:
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(RagError, expected):
                    validate_answer(answer, self.sources)

    def test_incomplete_and_malformed_generation_are_operational_errors(self):
        self.client.models.generate_content.return_value = generation(self.answer(), FinishReason.MAX_TOKENS)
        with self.assertRaisesRegex(RagError, "complete answer"):
            answer_from_matches(self.client, self.settings, "When?", self.matches)
        self.client.models.generate_content.return_value = SimpleNamespace(
            candidates=[SimpleNamespace(finish_reason=FinishReason.STOP)], text='{"status":"answered"}'
        )
        with self.assertRaisesRegex(RagError, "invalid structured answer"):
            answer_from_matches(self.client, self.settings, "When?", self.matches)

    def test_query_checks_index_before_creating_a_client(self):
        with TemporaryDirectory() as directory, patch.object(Settings, "create_gemini_client") as client:
            settings = Settings(Path(directory) / "missing-index", "")
            with self.assertRaisesRegex(RagError, "No index found"):
                query("When?", settings)
        client.assert_not_called()

    def test_cli_ingest_and_query_end_to_end_with_fake_gemini(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus"
            corpus.mkdir()
            (corpus / "harbor.txt").write_text(VENTURE_HOURS, encoding="utf-8")
            settings = Settings(root / "index", "fixture-key", embedding_dimensions=2)
            client_context = MagicMock()
            client = client_context.__enter__.return_value
            client.models.embed_content.return_value = SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])
            client.models.generate_content.return_value = generation(self.answer())
            stdout = StringIO()
            with patch.object(Settings, "from_env", return_value=settings), patch.object(
                Settings, "create_gemini_client", return_value=client_context
            ), redirect_stdout(stdout):
                self.assertEqual(main(["ingest", "--path", str(corpus)]), 0)
                self.assertEqual(main(["query", "When may I cancel?"]), 0)
            self.assertIn("indexed: 1 files, 1 chunks", stdout.getvalue())
            self.assertIn("[S1] harbor.txt, chunk 1", stdout.getvalue())
            self.assertEqual(client.models.embed_content.call_count, 2)

    def test_cli_invalid_input_exits_two(self):
        with redirect_stderr(StringIO()) as output, self.assertRaises(SystemExit) as error:
            main(["query", "Valid question?", "--top-k", "99"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("--top-k must be between", output.getvalue())

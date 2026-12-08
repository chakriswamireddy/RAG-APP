import math
import logging
from collections.abc import Sequence
from time import sleep

from google import genai
from google.genai import types

from rag.config import Settings
from rag.errors import GeminiRateLimitError, RagError, gemini_request


FORMAT_VERSION = "1"
BATCH_SIZE = 32
LOGGER = logging.getLogger(__name__)


def _embed(client: genai.Client, settings: Settings, texts: Sequence[str]) -> list[list[float]]:
    contents = [types.Content(parts=[types.Part.from_text(text=text)]) for text in texts]
    with gemini_request("embedding"):
        response = client.models.embed_content(
            model=settings.embedding_model,
            contents=contents,
            config=types.EmbedContentConfig(output_dimensionality=settings.embedding_dimensions),
        )

    vectors = [embedding.values or [] for embedding in response.embeddings or []]
    if len(vectors) != len(texts):
        raise RagError(f"Gemini returned {len(vectors)} embeddings for {len(texts)} inputs.")
    for vector in vectors:
        if len(vector) != settings.embedding_dimensions or not all(map(math.isfinite, vector)) or not any(vector):
            raise RagError("Gemini returned an invalid embedding vector.")
    return vectors


def embed_chunks(client: genai.Client, settings: Settings, chunks: Sequence[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = [f"title: none | text: {text}" for text in chunks[start:start + BATCH_SIZE]]
        try:
            embedded = _embed(client, settings, batch)
        except GeminiRateLimitError as error:
            if error.retry_after is None or not 0 <= error.retry_after <= 60:
                raise
            delay = min(math.ceil(error.retry_after) + 1, 60)
            LOGGER.warning("Gemini rate limit reached. Retrying the current embedding batch in %d seconds.", delay)
            sleep(delay)
            embedded = _embed(client, settings, batch)
        vectors.extend(embedded)
    return vectors


def embed_question(client: genai.Client, settings: Settings, question: str) -> list[float]:
    return _embed(client, settings, [f"task: question answering | query: {question}"])[0]

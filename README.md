# Local RAG CLI

Index a directory of PDFs, UTF-8 text, and Markdown, then ask questions with citations. Gemini embeds the documents and questions. LanceDB stores chunks locally and retrieves passages by cosine similarity. Gemini generates the answer from those passages, and the CLI verifies each citation against the retrieved text.

## Architecture

```mermaid
flowchart TD
    subgraph ingest [Ingest and index]
        documents["Local PDFs, text, and Markdown"] --> chunk["Extract text and split into chunks"]
        chunk --> embed_chunks["Gemini Embedding 2"]
        chunk --> publish["Publish chunks, vectors, and source metadata"]
        embed_chunks --> publish
    end

    publish --> db[("Local LanceDB index")]

    subgraph query [Ask a question]
        question["User question"] --> embed_query["Gemini Embedding 2"]
        embed_query --> retrieve["Retrieve top-k chunks by cosine similarity"]
        retrieve -->|Excerpts| generate["Gemini 3.5 Flash-Lite"]
        question --> generate
        generate --> verify["Check citation IDs and quotes against retrieved chunks"]
        verify --> output["Cited answer, partial answer, or insufficient evidence"]
    end

    db --> retrieve
```

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12. Create a [Gemini API key](https://aistudio.google.com/docs/api-key) with access to `gemini-embedding-2` and `gemini-3.5-flash-lite`. Set `GEMINI_API_KEY` in the environment or put `GEMINI_API_KEY=<your-key>` in a local `.env` file. The commands below use `.env`. If the key is already in the environment, omit `--env-file .env`.

```shell
uv python install 3.12
uv sync --locked
```

The Gemini API receives extracted text during ingestion, and questions and selected excerpts during querying. Use a corpus you can send to the API. [Gemini service tiers](https://aistudio.google.com/docs/pricing)

## Index and query

Run these commands from the project root. The fixture directory contains synthetic examples and a two-page PDF.

```shell
uv run --locked --env-file .env python -m rag ingest --path ./tests/fixtures/corpus
uv run --locked --env-file .env python -m rag query "When must South Gate visitors arrive?"
uv run --locked --env-file .env python -m rag query "Compare Harbor and Ridge Workshop cancellation windows." --top-k 8
```

The default index is `.rag/lancedb`. Set `RAG_DB_DIR` in the environment or in `.env` to select an independent index. Each ingestion describes the whole corpus for that index. Re-ingesting identical sources skips embedding calls. A changed corpus publishes a replacement after all chunks have been embedded. Run `query` again in a fresh process to reuse the persisted index.

Answers include the source path, physical PDF page where applicable, chunk number, stable chunk ID, and the exact supporting quote. The CLI states what it could not establish when only part of a question is answerable. For a question with insufficient evidence it prints `I don't know based on the provided documents.`

## Verify

```shell
uv run --locked python -m unittest discover -s tests
uv run --locked --env-file .env python -m tests.run_live_eval
```

The offline tests use fake Gemini responses and temporary indexes. The live evaluator uses a separate synthetic corpus with 52 documents and 53 chunks. It reports Recall@8, correctness, grounded claims, and citation accuracy. It uses separate CLI processes to verify that an index remains queryable when the original files are unavailable, that an identical ingest preserves the table version and chunk IDs, and that a changed corpus removes stale rows. It also checks page extraction on the local sample PDF.

Exact vector search still depends on semantic similarity. It can miss a short identifier or retrieve excerpts for only one side of a comparison. The CLI verifies that quotes occur in their cited chunks. Review the passages for semantic support when accuracy matters. PDFs need a text layer, and complex layouts can affect extraction. Changed corpora are fully re-embedded, LanceDB can retain older versions, and search time grows with the corpus.

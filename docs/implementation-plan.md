# Build a Plain-Vanilla RAG Application — Implementation Plan

Act as a senior AI engineer and software architect. Design a practical, end-to-end Retrieval-Augmented Generation (RAG) application that ingests documents, indexes their contents, and answers natural-language questions grounded in the indexed documents.

## 1. Primary Objective

Build a functional, reliable RAG application that can realistically be implemented within **60 minutes**.

Prioritize:
- Clean, correct, maintainable code.
- Retrieval accuracy and answer groundedness.
- Minimal infrastructure and dependencies.
- Reproducibility and ease of setup.
- Practical engineering decisions over sophisticated techniques.

This is a **plain-vanilla RAG implementation**, not an agentic or advanced RAG system.

## 2. Technical Requirements

Design the complete pipeline covering:

**Ingestion pipeline**
- Load documents from a specified directory.
- Extract and normalize document text.
- Split documents into meaningful chunks with appropriate overlap.
- Generate embeddings.
- Store embeddings, chunk content, and source metadata in a persistent vector store.

**Query pipeline**
- Accept a natural-language question.
- Generate the query embedding using the same embedding model.
- Retrieve the top-K relevant chunks.
- Construct a context-aware prompt.
- Generate an answer grounded strictly in the retrieved context.
- Return the answer with verifiable source citations.

## 3. Expected RAG Behaviour

The system must support:

- **Direct retrieval:** Answer questions whose answers exist within a single document.
- **Needle-in-a-haystack retrieval:** Locate specific facts buried within a large collection of otherwise unrelated content.
- **Cross-document reasoning:** Combine relevant information retrieved from multiple documents to answer a question.
- **Source attribution:** Cite the actual documents, page numbers where available, and relevant chunks supporting the answer.
- **Out-of-context handling:** If the retrieved evidence is insufficient, respond with "I don't know based on the provided documents."
- **Hallucination prevention:** Never fabricate information or citations, even when the LLM knows the answer from its pretraining.
- **Partial evidence handling:** Clearly distinguish supported information from information that cannot be established from the documents.

Treat these as measurable requirements, not assumed capabilities. Explain the limitations of standard top-K semantic retrieval, particularly for needle-in-a-haystack and cross-document questions.

## 4. Technology Selection

Select a modern, lightweight, and efficient technology stack.

Technology choices should be justified based on:
- Setup complexity.
- Retrieval quality.
- Development speed.
- Resource consumption.
- Maintainability.
- Suitability for the 60-minute implementation constraint.

Choose one concrete stack instead of presenting numerous alternatives.

Prefer local persistence and minimal external infrastructure. Clearly identify any required API keys, model downloads, or paid services.

Do not introduce a framework or abstraction unless it provides meaningful practical value.

## 5. Application Interface

No frontend is required.

A runnable CLI is sufficient, with separate commands for ingestion and querying.

Example:

```bash
uv sync

# Ingest and index documents
uv run python -m rag ingest --path ./documents

# Ask a question
uv run python -m rag query "What is the cancellation policy?"

# Ask a cross-document question
uv run python -m rag query "Compare the policies across both documents."
```

The persisted index must survive application restarts. Querying should not require re-indexing the documents.

## 6. Code Quality Standards

Code quality is the highest engineering priority.

Ensure:
- Clear separation of responsibilities.
- Descriptive naming conventions.
- Python type hints.
- Centralized, validated configuration.
- Sensible exception handling.
- Structured logging where useful.
- Environment-based secret management.
- Minimal code duplication.
- Clear dependency management.
- Predictable re-ingestion behaviour without silently duplicating chunks.
- Meaningful error messages for missing documents, empty indexes, and model failures.

Avoid unnecessary design patterns, excessive abstraction, premature optimization, and enterprise-style boilerplate.

## 7. Scope Restrictions

Do not introduce:
- LangGraph or multi-agent orchestration.
- Query rewriting or decomposition.
- Hybrid search.
- Reranking models.
- Knowledge graphs.
- Fine-tuning.
- Distributed infrastructure.
- Docker or cloud deployment unless absolutely necessary.
- Frontend interfaces.

Keep the implementation focused on the fundamental RAG pipeline.

## 8. Evaluation and Acceptance Criteria

Provide a small, reproducible evaluation dataset with sample documents and test questions covering:

| Test scenario | Expected behaviour |
|---|---|
| Direct factual question | Correct, grounded answer |
| Paraphrased question | Retrieves semantically relevant content |
| Needle-in-a-haystack question | Retrieves the specific buried fact |
| Cross-document question | Combines evidence from multiple documents |
| Unanswerable question | Returns "I don't know" |
| Partially answerable question | Answers only the supported portion |
| Citation validation | Every cited source exists and supports the corresponding claim |
| Application restart | Existing index remains queryable |
| Repeated ingestion | Does not silently create duplicate chunks |

Include a lightweight approach to evaluating retrieval Recall@K, answer correctness, groundedness, and citation accuracy.

Avoid building an elaborate evaluation framework.

## 9. Expected Deliverable

Generate a concrete, implementation-ready plan containing:

1. Scope and assumptions.
2. Selected technology stack with concise justifications.
3. End-to-end architecture and data flow.
4. Project directory structure.
5. Document and chunk metadata schema.
6. Chunking strategy with justified size and overlap.
7. Embedding model and vector storage configuration.
8. Retrieval strategy, similarity metric, and top-K configuration.
9. Context construction and grounded answer-generation strategy.
10. Citation format and validation mechanism.
11. Insufficient-evidence handling strategy.
12. File-by-file implementation responsibilities.
13. CLI commands and setup instructions.
14. Evaluation dataset and acceptance tests.
15. Minute-by-minute implementation roadmap within 60 minutes.
16. Known limitations and potential future improvements, clearly separated from the current implementation.

Make concrete engineering decisions rather than leaving important choices unresolved.

Do not start writing the application code yet. First, produce the implementation plan.

The final plan should be sufficiently precise that another developer can implement the entire application without making major architectural decisions.

**Guiding principle: Build the simplest RAG system that works correctly, can be evaluated objectively, and can be confidently explained in a technical interview.**
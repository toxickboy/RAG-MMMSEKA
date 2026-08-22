# Multi-Modal, Multi-Source Enterprise Knowledge Assistant

A RAG system built to go past "embed a PDF, ask a question." It ingests heterogeneous sources — PDFs with tables and images, websites, chat exports, structured database records — into one queryable knowledge base, and treats retrieval quality as the actual hard problem it is.

## What This Project Demonstrates

- Layout-aware document parsing, not naive text extraction
- Chunking strategy design and empirical comparison
- Hybrid retrieval (dense + sparse) with re-ranking
- Query transformation techniques for hard questions
- Structured vs. unstructured query routing
- Rigorous, metric-based evaluation instead of "it looks right"

## Core Features

- Ingestion pipeline that preserves document structure: tables, headers, and embedded figures (captioned, not dropped)
- Four chunking strategies implemented and benchmarked head-to-head: fixed-size, recursive, semantic, hierarchical
- Hybrid retrieval: dense embeddings + BM25, combined via reciprocal rank fusion
- Cross-encoder re-ranking on top-k candidates before generation
- Query transformation: query expansion, HyDE, multi-query retrieval
- Contextual retrieval — each chunk gets a short LLM-generated context prefix before embedding, to fix the "chunk loses meaning out of context" problem
- A router that decides whether a question needs vector search, SQL against structured data, or both
- Every answer is grounded with exact chunk + source citations, and unsupported claims are flagged
- RAGAS-based evaluation (faithfulness, answer relevance, context precision/recall) against a curated eval set

## Tech Stack & Why

### pgvector / Qdrant — instead of Pinecone
- **pgvector** is the default choice here because it lets vector search live in the same Postgres instance as the structured metadata (user, document collection, permissions), which simplifies the "hybrid structured + vector" routing layer significantly — one connection, one transaction boundary, one backup strategy, instead of keeping a separate vector DB in sync.
- **Qdrant** is included as the swappable alternative to demonstrate awareness of when a dedicated vector DB earns its complexity: better filtering performance at large scale, built-in hybrid search support, and payload-based filtering that's more ergonomic than hand-rolled SQL `WHERE` clauses on JSONB.
- **Pinecone** is deliberately not used: it's a fully managed, closed-source, paid service. For a skill-demonstration project, self-hosted options show I understand what's actually happening under the hood (index types, distance metrics, HNSW tuning) rather than treating retrieval as an API call to a black box.

### `unstructured` / PyMuPDF for parsing — instead of naive `PyPDF2` text extraction
- Real enterprise documents have tables, multi-column layouts, and embedded images — plain text extraction (`PyPDF2`, `pdfplumber` in basic mode) mangles tables into unreadable text soup and silently drops images. `unstructured` (or PyMuPDF with custom layout logic) preserves document structure, which directly determines retrieval quality — garbage chunking in, garbage retrieval out. This is the single highest-leverage decision in a RAG pipeline and is worth doing properly rather than defaulting to the simplest library.

### Hybrid search (dense + BM25) — instead of pure vector similarity
- Dense embeddings are excellent at semantic similarity but weak on exact-match cases: product codes, acronyms, proper nouns, numeric values — the kind of terms enterprise documents are full of. BM25 (sparse, keyword-based) catches exactly what embeddings miss. Reciprocal rank fusion combines both result sets without needing to hand-tune a weighting scheme. Pure vector search is the common default in tutorials, but it measurably underperforms hybrid search on precision for keyword-heavy enterprise content — a well-documented finding, not a hunch.

### Cross-encoder re-ranking — instead of trusting top-k from the retriever directly
- Bi-encoders (used for the initial retrieval) score query and document independently for speed, which sacrifices accuracy. A cross-encoder re-ranker scores the query and document jointly, which is slower but far more accurate — applying it only to the top-k candidates (not the whole corpus) gets the accuracy benefit at a fraction of the cost. This two-stage retrieve-then-rerank pattern is what separates "demo RAG" from retrieval that would actually be trusted in a real workflow.

### Contextual retrieval — instead of embedding raw chunks
- The classic RAG failure mode: a chunk says "the company's revenue grew by 12% that quarter" — but "the company" and "that quarter" are meaningless once separated from the surrounding document. Prepending a short LLM-generated context summary to each chunk before embedding (Anthropic's contextual retrieval technique) fixes this directly and is a strong differentiator to include, since most tutorial-level RAG projects skip it entirely.

### LangChain (for retrieval/document loaders) — instead of hand-rolling every integration
- LangChain's document loaders and text splitters cover a large surface of file types and chunking strategies out of the box, which saves reimplementing well-solved plumbing. It's used here specifically for ingestion/retrieval utilities, not as an opaque do-everything framework — the router, re-ranking, and evaluation logic are custom, so the project demonstrates understanding of the mechanics rather than just calling a library function and hoping it works.

### RAGAS — instead of manual spot-checking
- "I tried a few questions and the answers looked good" is not evaluation. RAGAS provides reproducible, automated metrics (faithfulness — does the answer contradict the retrieved context; answer relevance; context precision/recall) against a fixed eval set, so retrieval and chunking changes can be compared objectively over time. This is what turns "I built a RAG demo" into "I can show you the retrieval quality improved 15% after switching to hybrid search," which is a fundamentally stronger claim.

### FastAPI as the serving layer — instead of a Streamlit-only demo
- Streamlit is great for a quick interactive demo, but wrapping the pipeline in a proper API (even a minimal one) shows the retrieval system as a reusable service rather than a one-off script, and makes the evaluation harness callable in CI.

## Suggested Repo Structure

```
ingestion/
  parsers/          # PDF/HTML/chat parsing with structure preservation
  chunking/         # fixed, recursive, semantic, hierarchical strategies
  embeddings/       # embedding generation, contextual prefixing
retrieval/
  hybrid.py         # dense + BM25 + RRF
  reranker.py       # cross-encoder re-ranking
  query_transform.py # HyDE, multi-query, expansion
  router.py         # structured vs. unstructured routing
eval/
  ragas_runner.py
  eval_dataset/
api/
  main.py           # FastAPI serving layer
tests/
```

## Stretch Goals

- Multi-hop retrieval for questions that need evidence from multiple documents
- User feedback loop (thumbs up/down) feeding back into a fine-tuned re-ranker
- Per-document access control enforced at the retrieval layer, not just the UI

## Getting Started

```bash
uv sync                          # one command: installs all dependencies (virtual env)
docker-compose up -d             # optional: Postgres + pgvector / Qdrant
uv run python -m ingestion.run --path ./sample_docs
uv run uvicorn api.main:app --reload
uv run python -m eval.benchmark_chunking   # offline chunker comparison
uv run python -m eval.ragas_runner         # RAGAS eval (needs LLM credentials)
```

- Everything except the RAGAS evaluator installs with a plain `uv sync`.
- The heavy evaluation stack is optional: `uv sync --extra eval`.
- No Docker? Use the in-memory store instead of pgvector/Qdrant:
  `uv run python -m ingestion.run --path ./sample_docs --store memory`.
- `requirements.txt` is superseded by `pyproject.toml` (uv uses it as the single
  source of truth).

## Environment Variables

Set `HF_TOKEN` before starting the API to authenticate Hugging Face Hub model
downloads and avoid unauthenticated rate limits:

```bash
# PowerShell
$env:HF_TOKEN = "hf_..."

# macOS/Linux
export HF_TOKEN="hf_..."
```

The app also supports `HUGGING_FACE_HUB_TOKEN`; if only `HF_TOKEN` is set, it is
mirrored for libraries that still read the older variable name.

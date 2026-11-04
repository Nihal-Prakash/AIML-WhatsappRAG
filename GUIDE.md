# How this RAG repository works

A local, single-process retrieval-augmented question-answering app. Python owns files, provenance, SQLite, retrieval policy, and the CLI; C++/llama.cpp embeds text and searches vectors; Ollama generates cited answers. The **embedding model** finds passages; the separate **language model** writes answers. No remote vector database or hosted API is required.

```mermaid
flowchart LR
    A["main.py CLI"] --> B["File scan + validation"] --> C["Format extraction"] --> D["Token-bounded chunks"] --> E["C++ BGE embedder"] --> F[("SQLite: sources, chunks, float32 vectors, FTS5")]
    F --> G["Reload C++ VectorStore"]
    A --> H["Query"] --> I{"Page/slide locator?"}
    I -->|yes| F
    I -->|no| J["BGE query vector + exact vector search"]
    G --> J
    J --> K["Fuse with FTS5; expand neighboring evidence"]
    F --> K
    K --> L{"search or chat?"}
    L -->|search| M["Show passages"]
    L -->|chat| N["Ollama + citation check"]
```

## Get running

From the project root, with a local Ollama server and the chosen answer model installed:

```sh
/usr/bin/python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
cmake -S embedder -B embedder/build -DCMAKE_BUILD_TYPE=Release
cmake --build embedder/build -j 4 --target cpp_embedder test_embedder
# Place documents in sources/; provide embedder/models/bge-base-en-v1.5.gguf
.venv/bin/python main.py ingest            # synchronize only
.venv/bin/python main.py status            # inventory/status; no model load
.venv/bin/python main.py search 'graph algorithms'  # inspect evidence, no Ollama
.venv/bin/python main.py                   # synchronize, then interactive answers
```

`main.py ingest /another/directory` indexes another root into the same database. `search` and interactive mode always synchronize `sources/` before querying; `status` reads the manifest without synchronizing. `--no-progress` and `--verbose` work before or after subcommands. `RAG_LANGUAGE_MODEL` selects an Ollama model; the current code default is `hf.co/gguf/Qwen3.5-2B-GGUF:Q4_K_M` (`main.py:16`). For example, `RAG_LANGUAGE_MODEL=qwen3:14b .venv/bin/python main.py` uses that model if installed. Changing the language model does **not** re-embed documents.

## Ownership and data flow

| File | Responsibility |
| --- | --- |
| [`main.py`](main.py) | CLI, model/build selection, sync-before-query, Ollama request and output citation check. |
| [`ingestion/`](ingestion/) | Scanner/validator, format-specific extraction, `Document` → `Element` → `Chunk`, native-token-aware splitting. It does **not** own the vector index. |
| [`rag_backend/index.py`](rag_backend/index.py) | `KnowledgeIndex`: the sole owner of sync, SQLite, FTS5, C++ store, retrieval and provenance. |
| [`rag_backend/progress.py`](rag_backend/progress.py) | Throttled stage timers, per-file counts and separate embedded/reused counts. |
| [`embedder/src/`](embedder/src/) + [`embedder/include/`](embedder/include/) | llama.cpp GGUF inference, normalized embeddings, contiguous exact-search VectorStore; pybind11 exposes both to Python. |
| `.rag_index/index.sqlite3` | **Durable managed data**, not a disposable cache. `sources` records status/identity, `chunks` stores text, JSON location and packed float32 embedding; `chunks_fts` is the lexical index. |
| [`tests/test_ingestion.py`](tests/test_ingestion.py), [`benchmarking/ingestion_benchmark.py`](benchmarking/ingestion_benchmark.py) | Native-backed temporary-fixture integration checks and isolated throughput measurements. |

### Ingestion and incremental updates

1. `FileScanner` walks a root in deterministic path order; `FileValidator` rejects office lock files, empty/oversize/nonregular files and errors. Hidden paths and symlinks are skipped. The project root itself is refused so it cannot accidentally index both source documents and generated artifacts.
2. Each accepted file is hashed from its **bytes**, even when size/mtime match. Its `source_id` incorporates the absolute root and relative path; an unchanged successful file with the same parser version, chunk configuration and embedding-model SHA-256 skips parsing/embedding. Separate roots cannot collide just because filenames match.
3. [`documents.extract`](ingestion/parsers/documents.py) routes by extension. Text/Markdown/source code, CSV/TSV, JSON/JSONL, HTML/XML, PDF, DOCX/XLSX/PPTX become elements with available page, slide, sheet/cell, row, section or code-line locations. A PDF is first grouped into **one element per nonempty physical page**; otherwise a long book could exhaust the chunk cap merely from paragraph overhead. There is no OCR or execution of document scripts/macros.
4. [`chunks_for`](ingestion/structured_chunker.py) uses the **actual GGUF tokenizer**, prefixes heading context, splits over-budget elements (code preferentially on lines, tables with column labels), and overlaps only splits of oversized elements. Each chunk retains source/location metadata and a content-derived ID. Defaults: 192 tokens with up to 24 tokens of overlap; the present native model has a 256-token *effective per-sequence* maximum, not simply its advertised training context.
5. For a changed file, identical text reuses an existing **same-model** embedding, including after restart; new duplicate text is embedded once, with a bounded cross-file cache for the current sync. C++ batches at most eight sequences up to the configured token batch budget, pools model output (mean fallback), then L2-normalizes. pybind11 transfers little-endian float32 blobs rather than boxing 768 Python floats per vector.
6. The source is re-hashed to detect mid-ingest changes. SQLite replaces that file's manifest/chunks/embeddings **atomically**. Insert/delete triggers maintain FTS5 in the same transaction; an older database gets a one-time transactional FTS5 backfill. A failed/unsupported/changed source loses stale searchable chunks and records an error; readable documents with blank PDF pages are `partial`. Failed files retry next sync. Deletions affect only the scanned root.
7. SQLite is authoritative; the C++ `VectorStore` is a replaceable in-memory search snapshot. At startup or after committed changes, `reload()` bulk-loads packed vectors and a compact vector-ID mapping. An unchanged in-process sync keeps the existing snapshot. A nonblocking local advisory lock prevents another writer/search process from using a stale snapshot concurrently.

Limits are enforced, not silently truncated: 10,000 files, 16 directory levels, 64 MiB per file, 2,000 PDF pages, 20,000 elements and 5,000 chunks per document; Office ZIPs have member/uncompressed-size caps. Image-only files without text fail; blank pages in otherwise readable PDFs produce warnings. Filesystem/network failures and hostile compressed inputs still warrant OS-level resource limits for untrusted corpora.

### From question to answer

- `KnowledgeIndex.search(query)` is the lower-level **semantic-only** top-k chunk API. The C++ store scans all normalized vectors and ranks by dot product (cosine similarity), not approximate nearest-neighbor search; SQLite supplies metadata only for hits.
- `KnowledgeIndex.evidence(query)` is what the CLI uses. Explicit `page 1217`, `third slide`, etc. query stored provenance rather than hoping the embedding understands a page number; “last indexed page” uses SQL `MAX`. If several files share a requested location, supply a filename. PDF positions are 1-based **file pages**, not necessarily printed page labels.
- Ordinary queries take the top 16 semantic chunks and up to 20 SQLite FTS5/BM25 lexical matches; a simple rank fusion picks candidates. Nearby chunks or chunks on the same page/slide are expanded into bounded passages (normally 450 native tokens, 800 for explicit locations). Usually up to three passages survive; an exact informative phrase can focus on only the best passage, while comparison questions keep several. The 0.78 semantic cutoff applies **only if lexical search found nothing** and is an uncalibrated heuristic, not a probability of correctness.
- `search` prints evidence. Interactive mode sends a single user message with numbered passages and the question; it asks Ollama to synthesize relevant evidence, cite `[n]`, explain short topics, and abstain only if evidence is insufficient (`think=False`, temperature 0, no streaming). No evidence skips Ollama. After generation, `answer()` accepts exact abstention and valid citation numbers; it shows an uncited answer with an explicit verification warning rather than discarding it, but rejects out-of-range citations. **Citation syntax is not factual verification**: a valid marker can still support an invented claim.

This also explains two common surprises: “what sources are indexed?” is **metadata**, not a passage question—use `main.py status`; and a vague “graph algorithms” prompt can retrieve relevant text yet still be refused by the answer model. A model's Ollama chat template and ability to honor evidence/citation instructions matter independently of retrieval quality. Diagnose poor answers in order: extracted text → retrieved passages → exact prompt/template → raw model response → citation filter. If the question asks for *all kinds* in a book, unrelated top-three passages cannot supply a complete answer; retrieval needs broader chapter/contents evidence.

## Why these boundaries?

- **SQLite + native search, not two vector databases:** transactions keep text, provenance and vectors together; FTS5 adds exact terms cheaply, while the existing C++ store keeps semantic ranking fast and simple. Rebuild on startup trades startup time for straightforward recovery and no second durable vector format.
- **Hybrid retrieval + structural routing:** embeddings help paraphrases, FTS5 recovers names/terms, and direct page/slide SQL answers questions whose semantics are really about coordinates. Page-scoped expansion repairs isolated-chunk context loss without re-embedding the book.
- **Bounded work + precise invalidation:** byte hashes catch edits that timestamps miss; parser/chunker/model identities prevent stale vectors; source-scoped transactions and deletion avoid half-updated answers. The writer lock matters because the in-memory store is not automatically updated by another process's SQLite commit.
- **CPU first; GPU opt-in:** `RAG_EMBEDDER_BUILD=build-vulkan` selects a separately built Vulkan extension and defaults to 2,048 batch tokens (CPU: 512). `RAG_EMBED_THREADS` and `RAG_EMBED_BATCH_TOKENS` tune throughput. CPU/GPU or batch-shape arithmetic can slightly change embeddings/rankings, but the persistence identity hashes **model bytes, not compute backend**; switching builds can mix numerical variants. Evaluate recall before relying on that mixture.

The system deliberately has no watcher, OCR, ANN index, cross-document provenance verifier or general agent/tool router. The most valuable quality test is a small labeled set with answerable and unanswerable queries, measuring retrieval recall separately from answer grounding; a successful ingestion count is not an answer-quality metric.

## Checks and further detail

```sh
.venv/bin/python tests/test_ingestion.py
embedder/build/test_embedder embedder/models/bge-base-en-v1.5.gguf 'cat facts'
.venv/bin/python benchmarking/ingestion_benchmark.py --output benchmarking/results/local-cpu.json
# Optional existing Vulkan build:
RAG_EMBEDDER_BUILD=build-vulkan RAG_EMBED_BATCH_TOKENS=2048 .venv/bin/python tests/test_ingestion.py
```

The integration test creates temporary documents/indexes (including a long sparse PDF) and checks update/delete/retry, restart, provenance, packed-vector parity, FTS5 and evidence paths without editing `sources/`. The benchmark likewise uses temporary data; its output path **does** receive results. See [`README.md`](README.md) for prerequisites/format caveats, [`docs/optimization-notes.md`](docs/optimization-notes.md) for measured tradeoffs and rollback context, and [`docs/architecture.mmd`](docs/architecture.mmd) for the full flowchart. Back up `.rag_index/index.sqlite3` before manual recovery; this directory is not currently a Git repository, so do not assume Git-based rollback.

# How this RAG repository works

A local, single-process retrieval-augmented question-answering app. Python owns files, provenance, SQLite, retrieval policy, and the CLI; C++/llama.cpp embeds text and searches vectors; Ollama generates cited answers. The **embedding model** finds passages; the separate **language model** writes answers. No remote vector database or hosted API is required.

```mermaid
flowchart LR
    A["main.py CLI"] --> B["File scan + validation"] --> C["Format extraction"] --> D["Token-bounded chunks"] --> E["C++ BGE embedder"] --> F[("SQLite: sources, chunks, float32 vectors")]
    F --> G["Reload C++ VectorStore"]
    A --> H["Query"] --> J["BGE query vector + full-index cosine scan"]
    G --> J
    J --> K["Filter scores >= 0.667; sort descending"]
    K --> P["Pack evidence within model-token budget"]
    P --> L{"search or chat?"}
    L -->|search| M["Show all qualifying chunks + diagnostics"]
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
| [`rag_backend/index.py`](rag_backend/index.py) | `KnowledgeIndex`: the sole owner of sync, SQLite, C++ store, threshold retrieval and provenance. |
| [`rag_backend/progress.py`](rag_backend/progress.py) | Throttled stage timers, per-file counts and separate embedded/reused counts. |
| [`embedder/src/`](embedder/src/) + [`embedder/include/`](embedder/include/) | llama.cpp GGUF inference, normalized embeddings, contiguous exact-search VectorStore; pybind11 exposes both to Python. |
| `.rag_index/index.sqlite3` | **Durable managed data**, not a disposable cache. `sources` records status/identity; `chunks` stores text, JSON location and packed float32 embedding. Old indexes can retain unused FTS tables. |
| [`tests/test_ingestion.py`](tests/test_ingestion.py), [`benchmarking/ingestion_benchmark.py`](benchmarking/ingestion_benchmark.py) | Native-backed temporary-fixture integration checks and isolated throughput measurements. |

### Ingestion and incremental updates

1. `FileScanner` walks a root in deterministic path order; `FileValidator` rejects office lock files, empty/oversize/nonregular files and errors. Hidden paths and symlinks are skipped. The project root itself is refused so it cannot accidentally index both source documents and generated artifacts.
2. Each accepted file is hashed from its **bytes**, even when size/mtime match. Its `source_id` incorporates the absolute root and relative path; an unchanged successful file with the same parser version, chunk configuration and embedding-model SHA-256 skips parsing/embedding. Separate roots cannot collide just because filenames match.
3. [`documents.extract`](ingestion/parsers/documents.py) routes by extension. Text/Markdown/source code, CSV/TSV, JSON/JSONL, HTML/XML, PDF, DOCX/XLSX/PPTX become elements with available page, slide, sheet/cell, row, section or code-line locations. A PDF is first grouped into **one element per nonempty physical page**; otherwise a long book could exhaust the chunk cap merely from paragraph overhead. There is no OCR or execution of document scripts/macros.
4. [`chunks_for`](ingestion/structured_chunker.py) uses the **actual GGUF tokenizer**, prefixes heading context, splits over-budget elements (code preferentially on lines, tables with column labels), and overlaps only splits of oversized elements. Each chunk retains source/location metadata and a content-derived ID. Defaults: 192 tokens with up to 24 tokens of overlap; the present native model has a 256-token *effective per-sequence* maximum, not simply its advertised training context.
5. For a changed file, identical text reuses an existing **same-model** embedding, including after restart; new duplicate text is embedded once, with a bounded cross-file cache for the current sync. C++ batches at most eight sequences up to the configured token batch budget, pools model output (mean fallback), then L2-normalizes. pybind11 transfers little-endian float32 blobs rather than boxing 768 Python floats per vector.
6. The source is re-hashed to detect mid-ingest changes. SQLite replaces that file's manifest/chunks/embeddings **atomically**. A failed/unsupported/changed source loses stale searchable chunks and records an error; readable documents with blank PDF pages are `partial`. Failed files retry next sync. Deletions affect only the scanned root.
7. SQLite is authoritative; the C++ `VectorStore` is a replaceable in-memory search snapshot. At startup or after committed changes, `reload()` bulk-loads packed vectors and a compact vector-ID mapping. An unchanged in-process sync keeps the existing snapshot. A nonblocking local advisory lock prevents another writer/search process from using a stale snapshot concurrently.

Limits are enforced, not silently truncated: 10,000 files, 16 directory levels, 64 MiB per file, 2,000 PDF pages, 20,000 elements and 5,000 chunks per document; Office ZIPs have member/uncompressed-size caps. Image-only files without text fail; blank pages in otherwise readable PDFs produce warnings. Filesystem/network failures and hostile compressed inputs still warrant OS-level resource limits for untrusted corpora.

### From question to answer

- `KnowledgeIndex.search(query)` scans every normalized vector. C++ retains scores >= `SIMILARITY_THRESHOLD` (0.667) and returns all qualifying chunk indices in descending-score order, breaking ties by native insertion order. SQLite supplies text, page/slide metadata and source information only for hits.
- `pack_context()` deduplicates identical text and fits highest-ranked evidence within 6,000 generator-compatible tokens, counting paths, location and citation labels as well as text. It checks the full raw prompt within an explicit 8,192-token Ollama context (or smaller model training context), reserving 1,024 response tokens and a 256-token chat-template margin. The default tokenizer JSON is cached separately and SHA-256 verified; another `RAG_LANGUAGE_MODEL` requires a matching `RAG_TOKENIZER_JSON`. The template margin was checked against the default Ollama model, not every possible custom template.
- `search` prints all qualifying chunks; interactive mode sends only packed evidence and the question. Both show qualifying/supplied/budget-excluded counts, with similarity scores under `--verbose`. No evidence skips Ollama. The prompt asks for synthesis, `[n]` citations and abstention when insufficient (`think=False`, temperature 0). `answer()` rejects out-of-range references; uncited responses carry a verification warning. **Citation syntax is not factual verification**.

This also explains two common surprises: “what sources are indexed?” is **metadata**, not a passage question—use `main.py status`; and an absolute cutoff can still retrieve hundreds of loosely related chunks. The token budget then supplies only the highest-ranked subset, not a guarantee of topical completeness. Direct page-number queries no longer route by stored page metadata; use `search` to inspect evidence and `status` for inventory. Evaluate retrieval coverage separately from answer grounding.

## Why these boundaries?

- **SQLite + native search, not two vector databases:** transactions keep text, provenance and vectors together; the existing C++ store scans contiguous vectors without a fixed-count heap. Rebuild on startup trades startup time for straightforward recovery.
- **Separation of concerns:** the retriever returns all qualifying chunks, while only the context packer imposes the model-token limit. No alternate lexical or structural retrieval path bypasses the similarity threshold.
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

The integration test creates temporary documents/indexes (including a long sparse PDF) and checks update/delete/retry, restart, provenance and packed-vector parity without editing `sources/`. `tests/test_threshold.py` uses synthetic vectors for exact float32 boundary and budget cases. The benchmark uses temporary data; its output path **does** receive results. See [`README.md`](README.md) for prerequisites and [`docs/optimization-notes.md`](docs/optimization-notes.md) for historical optimization measurements. Back up `.rag_index/index.sqlite3` before manual recovery.

# Local C++ RAG — document ingestion

This keeps the existing llama.cpp BGE embedder, pybind11 bindings and C++ VectorStore. Python extracts/chunks documents and commits metadata plus native embeddings to SQLite; search rebuilds the same C++ VectorStore from committed vectors on startup. The answer path scans every indexed vector, retains all chunks with cosine similarity >= 0.667, then fits the highest-ranked evidence into a 6,000-token budget before calling Ollama.

The active pipeline is described in [GUIDE.md](GUIDE.md). Earlier optimization experiments and their historical architecture are recorded in [optimization notes](docs/optimization-notes.md).

## Setup and commands

Clone with submodules (`git clone --recurse-submodules <repo-url>`, or run `git submodule update --init --recursive` after an ordinary clone). The embedding GGUF, indexed documents and SQLite database are not tracked. From the project root (Linux, Python 3.14 and a CMake toolchain):

    mkdir -p embedder/models
    curl -fL https://huggingface.co/CompendiumLabs/bge-base-en-v1.5-gguf/resolve/main/bge-base-en-v1.5-q4_k_m.gguf -o embedder/models/bge-base-en-v1.5.gguf
    printf '%s  %s\n' 74aebb552ea73b271d3b9c709923b4b7633b304fbc897a0498e52a180c3a9da9 embedder/models/bge-base-en-v1.5.gguf | sha256sum -c -
    /usr/bin/python3 -m venv --system-site-packages .venv
    .venv/bin/pip install -r requirements.txt
    cmake -S embedder -B embedder/build -DCMAKE_BUILD_TYPE=Release
    cmake --build embedder/build -j 4 --target cpp_embedder test_embedder
    .venv/bin/python main.py ingest
    .venv/bin/python main.py ingest sources/
    .venv/bin/python main.py status
    .venv/bin/python main.py search 'What is discussed in the report?'
    .venv/bin/python main.py

With `.venv` activated, use `python main.py ...` instead. The compiled extension is loaded from `embedder/build/`. Put only documents you want indexed in `sources/`; the default command creates it if needed. Subsequent starts synchronize changed files without overwriting source documents. For interactive answers, start Ollama and pull the default `hf.co/gguf/Qwen3.5-2B-GGUF:Q4_K_M` model (`ollama pull hf.co/gguf/Qwen3.5-2B-GGUF:Q4_K_M`), or select an installed model with `RAG_LANGUAGE_MODEL`. `search` returns evidence without asking Ollama. Both `search` and interactive mode synchronize `sources/` first; `status` does not. This repository includes no license for its first-party code; decide one before inviting reuse.

## Evidence and answer quality

`KnowledgeIndex.search(query)` scans every persisted, normalized vector in C++ and returns every chunk scoring at least `SIMILARITY_THRESHOLD = 0.667`, sorted by similarity. There is no fixed retrieval count, lexical shortcut, or page/slide routing: provenance remains attached to each chunk, but page-number and source-inventory questions are not reliably solved by semantic similarity alone. The 0.667 cutoff is experimental, not a relevance probability. Old FTS tables in existing databases are left intact but not queried; no embeddings are regenerated.

`pack_context` deduplicates identical text, counts tokens with the configured generator's compatible tokenizer (including source labels and citation markers), and packs higher-ranked chunks within `MAX_CONTEXT_TOKENS = 6000`. It also checks the entire prompt against the configured model context minus 1,024 response tokens and a 256-token chat-template margin; Ollama receives `num_ctx` and `num_predict` explicitly. The default Qwen3.5-2B tokenizer is downloaded once into `~/.cache/rag/` from a pinned source and SHA-256 verified; set `RAG_TOKENIZER_JSON` to a compatible tokenizer when changing `RAG_LANGUAGE_MODEL`. `RAG_MODEL_CONTEXT_TOKENS` defaults to 8192 and is capped by Ollama's reported model training context. No qualifying chunks means no LLM call and the established refusal. Counts for qualifying, supplied, duplicate and budget-excluded chunks are printed separately from the answer; `--verbose` displays scores. The prompt still requires grounded citations, but citation syntax is not factual verification.

Ingestion shows throttled stage progress by default (model, discovery, extraction, chunking, embedding, indexing) and a short timing summary. Use `--no-progress` to disable it or `--verbose` for native llama.cpp details; flags work before or after a subcommand. Warnings/errors remain visible in normal mode. For example: `.venv/bin/python main.py ingest --no-progress`. A bounded list of source paths provides an exact file-count percentage (not a time estimate); documents are still processed one at a time. Embedding also shows the current file's chunk percentage and, when reliable, its ETA. The interactive prompt appears only when vectors are indexed; if none are searchable, it reports that instead of offering an empty prompt. Ctrl+C exits the prompt without a traceback. When stdout/stderr is redirected, updates are newline-separated rather than terminal-line redraws.

Progress distinguishes newly `embedded` chunks from `reused` vectors. An edited file reuses its existing same-model vectors when chunk text is identical, including after restarting the process; duplicate new texts are embedded once. Provenance and every chunk row remain separate. Unchanged in-process syncs retain the existing native store. Packed float32 transfer avoids converting all stored coordinates to Python float objects; only qualifying-hit metadata is loaded for search.

CPU defaults are up to 8 threads in the CLI and a 512-token native batch budget (still 256 tokens per sequence). Override with `RAG_EMBED_THREADS` and `RAG_EMBED_BATCH_TOKENS` (256–2048). Changing these does not change chunk size, model, pooling, or normalization, but arithmetic can vary slightly with batch shape.

## Optional RTX/Vulkan acceleration

The separate `embedder/build-vulkan/` build was built and exercised on the local RTX 4060. CPU remains the default because GPU arithmetic changed some historical rankings; see the notes before choosing a backend for a recall-sensitive workload.

    RAG_EMBEDDER_BUILD=build-vulkan .venv/bin/python main.py ingest
    RAG_EMBEDDER_BUILD=build-vulkan .venv/bin/python main.py

This selects a 2048-token batch budget by default; `RAG_EMBED_BATCH_TOKENS` still overrides it. Omit `RAG_EMBEDDER_BUILD` or set it to `build` to use the optimized CPU build. Existing persisted embeddings are retained, not forcibly regenerated; switching backends can therefore mix same-model CPU/GPU numerical variants. Validate representative queries if ranking stability matters.

With system Vulkan development headers, `glslc`, and SPIR-V headers available, a clean GPU build is:

    cmake -S embedder -B embedder/build-vulkan -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
    cmake --build embedder/build-vulkan -j 4 --target cpp_embedder test_embedder

On this machine the missing build tools were extracted from Fedora `glslc` and `spirv-headers-devel` RPMs into `embedder/build-vulkan/toolchain/`, and CMake already points there. An incremental rebuild uses the second command directly. The detailed non-root reproduction commands are in the notes. Runtime links only to the generated build libraries and installed Vulkan/system libraries, not the scratch directory.

## Formats and limits

Recursive `sources/`, routed by file extension: TXT, LOG, Markdown, PDF, DOCX, XLSX, CSV/TSV, JSON/JSONL, HTML, XML, common source code, PPTX. Parsers are deterministic; no document macros/scripts/attachments execute. PDF requires PyMuPDF, Word requires python-docx, spreadsheets require openpyxl, presentations require python-pptx. CSV/XLSX rows retain header/value pairs; provenance includes page, sheet/cell range, section and/or source-code line range when available. Read-only spreadsheet formulas use cached values; absent caches cannot be reconstructed. PDF page extraction does not preserve all table structure. Image-only PDFs require external OCR (not enabled). XML DTD/entities are rejected. PDFs, OOXML and malformed UTF-8 may be marked failed, not treated as empty successes.

The scanner skips symlinks/hidden files, caps recursion at 16 and files at 10,000; maximum file size is 64 MiB. ZIP documents have a 2,000 member / 128 MiB declared-extraction cap. Documents have a 20,000-element, 5,000-chunk cap; PDFs 2,000 pages. PDF text is grouped by page before token-based chunking, so long books can fit without losing page provenance. Blank/image-only pages are warned about and can mark an otherwise indexed file `partial`; OCR is not enabled. Python format libraries can still be affected by adversarial compressed streams; run ingestion on untrusted documents with OS resource limits. There is no watcher. The active GGUF's training context is 512 tokens, but the existing embedder's eight-sequence context allows 256 tokens per sequence; ingestion defaults to 192 native-token chunks with 24-token overlap on oversized elements. The English BGE model is not a multilingual retrieval guarantee. `KnowledgeIndex(..., target_tokens=..., overlap_tokens=...)` configures chunking; `RAG_EMBEDDING_MODEL` points at a different compatible 768-dimensional GGUF for a future migration, with SHA-256 identity preventing mixing vectors from different model files. Additional model dimensions require changing the existing VectorStore boundary intentionally.

For the current 1,313-page algorithms PDF, `partial` means seven pages have no extractable text; the other pages produced 4,611 searchable chunks. PDF page 1217 and the last indexed page (1313) were verified against the live index. A larger PDF can still hit the 2,000-page or 5,000-chunk bound; the fix does not silently drop pages to fit.

## Updates and recovery

`.rag_index/index.sqlite3` stores the source manifest, original chunk text/provenance and float32 embeddings; this is managed data—back it up and do not manually delete it. Content SHA-256 is recomputed incrementally on every sync, including when timestamp/size are unchanged. Unchanged successful files retain vector IDs and are never embedded again. Modified files are transactionally replaced; deleted files lose only their managed chunks. Failed/unsupported/oversized files are recorded and their previous managed vectors removed so stale text cannot be retrieved. Failed files retry on the next sync; partial extraction with readable content is recorded as `partial`. SQLite commits each file atomically; on restart VectorStore is repopulated from committed rows. One writer/search process holds a local advisory lock to keep its in-memory C++ index in sync. Custom `ingest <directory>` uses the same database, but deletion checks are scoped to that particular directory; the default startup sync only watches `sources/`.

## Check

    .venv/bin/python tests/test_ingestion.py
    RAG_EMBEDDER_BUILD=build-vulkan RAG_EMBED_BATCH_TOKENS=2048 .venv/bin/python tests/test_ingestion.py
    embedder/build/test_embedder embedder/models/bge-base-en-v1.5.gguf 'cat facts'

Isolated performance check (temporary source/index directories; does not ingest your corpus):

    .venv/bin/python benchmarking/ingestion_benchmark.py --output benchmarking/results/local-cpu.json
    .venv/bin/python benchmarking/ingestion_benchmark.py --build-dir embedder/build-vulkan --batch-tokens 2048 --output benchmarking/results/local-vulkan.json

The integration test uses temporary PDF/DOCX/XLSX/text/PPTX fixtures (including a sparse 1,002-page PDF) and the real C++ backend; it never alters user source documents. Legacy demo/benchmark code was removed after a usage audit; the current benchmark is `benchmarking/ingestion_benchmark.py`. Historical benchmark reports/results remain available. Real isolated Ollama checks on the presentation and the long PDF, plus limitations and rollback details, are recorded in the optimization notes.

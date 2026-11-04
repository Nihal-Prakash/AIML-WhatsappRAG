flowchart TD
    CLI["main.py: ingest / search / interactive / status"]
    STATUS["status: read manifest and chunk counts; no model"]
    MODEL["Load BGE GGUF through cpp_embedder; CPU default or opt-in Vulkan"]
    OWNER["rag_backend.index.KnowledgeIndex: writer lock + SQLite + model SHA-256"]
    ROOT["sources/ or explicit ingestion directory; reject project root"]
    SCAN["FileScanner + FileValidator: bounded recursion, no symlinks, size limits"]
    HASH["Hash source bytes; compare parser, chunker and model identity"]
    SAME{"Successful and unchanged?"}
    SKIP["Keep committed chunks; skip extraction and embedding"]
    PARSE["documents.extract: text / PDF by page (max 2000) / Office / tables / JSON / HTML / XML"]
    DOC["Document + Elements: text, page, sheet, cell, section, line provenance"]
    CHUNK["structured_chunker.chunks_for: native token budget, headings, overlap, stable IDs"]
    REUSE["Reuse same-model unchanged chunk text; deduplicate misses; bounded sync cache"]
    EMBED["C++ Embedder: token-bounded CPU or GPU batches, pool, normalize; packed float32"]
    CHECK["Re-hash source: reject modifications during ingestion"]
    COMMIT["Atomic per-file replace: source manifest + chunks + float32 vectors"]
    FAIL["Record failed / skipped / unsupported; remove stale source chunks"]
    DELETE["Remove deleted sources only within the scanned root"]
    DB[(".rag_index/index.sqlite3: durable source of truth")]
    FTS["SQLite FTS5: one-time backfill + transactional insert/delete triggers"]
    LOAD["If dirty or startup: bulk-load packed vectors + compact vector IDs"]
    VS["C++ VectorStore: contiguous float storage"]
    EMPTY{"Any indexed vectors?"}
    ZERO["Report no searchable documents; exit"]
    READY{"Command?"}
    DONE["ingest: print synchronization summary and exit"]
    QUERY["Validate query"]
    LOC{"Explicit slide/page or last indexed page?"}
    ROUTE["Route by exact location or max indexed page; disambiguate filename"]
    SEM["Embed query with BGE"]
    TOP["C++ exact vector search: top 16 candidates"]
    FUSE["FTS5 lexical candidates + semantic ranks"]
    EXPAND["Collect bounded slide/page or neighboring chunks"]
    FOCUS["Focus best passage for an exact query phrase; retain multiple for comparisons"]
    GATE{"Candidate evidence passes conservative gate?"}
    ABSTAIN["No evidence: abstain without model call"]
    HITS["Numbered coherent passages with source + location"]
    PRINT["search: print evidence passages"]
    PROMPT["interactive: grounded prompt with numbered evidence"]
    LLM["Ollama selected model; deterministic, buffered reply"]
    CITECHECK{"Valid, absent, or invalid citations?"}
    ANSWER["Display answer; flag uncited response"]
    REFUSE["Invalid citation: show evidence, not false attribution"]
    PROGRESS["Progress: throttled stage timing, files %, current-file chunks %"]

    CLI -->|status| STATUS --> DB
    CLI -->|other commands| MODEL --> OWNER --> ROOT --> SCAN --> HASH --> SAME
    SAME -->|yes| SKIP --> DELETE
    SAME -->|no / retry| PARSE --> DOC --> CHUNK --> REUSE
    REUSE -->|misses only| EMBED --> CHECK --> COMMIT --> DB
    REUSE -->|cached vectors| CHECK
    SCAN -->|rejected or unsupported| FAIL
    PARSE -->|failure| FAIL
    CHUNK -->|failure| FAIL
    REUSE -->|failure| FAIL
    EMBED -->|failure| FAIL
    CHECK -->|changed| FAIL --> DB
    COMMIT --> DELETE
    DELETE --> DB
    DB --> FTS
    DELETE --> LOAD
    DB --> LOAD --> VS --> EMPTY
    EMPTY -->|none| ZERO
    EMPTY -->|yes| READY
    READY -->|ingest| DONE
    READY -->|search or interactive| QUERY --> LOC
    LOC -->|yes| ROUTE --> EXPAND
    LOC -->|no| SEM --> TOP --> FUSE --> EXPAND
    VS --> TOP
    FTS --> FUSE
    EXPAND --> FOCUS --> GATE
    GATE -->|no| ABSTAIN
    GATE -->|yes| HITS
    HITS -->|search| PRINT
    HITS -->|interactive| PROMPT --> LLM
    LLM --> CITECHECK
    CITECHECK -->|cited or uncited| ANSWER
    CITECHECK -->|explicit abstention| ABSTAIN
    CITECHECK -->|invalid| REFUSE
    ANSWER -->|next question| QUERY
    ABSTAIN -->|next question| QUERY
    REFUSE -->|next question| QUERY
    OWNER -.-> PROGRESS

"""Incremental ingestion; SQLite is the durable commit, C++ VectorStore is the search index."""
import hashlib
import fcntl
import json
import re
import sqlite3
import time
from array import array
from collections import OrderedDict
from pathlib import Path

from ingestion.config import IngestionConfig
from ingestion.scanner import FileScanner
from ingestion.validation import FileValidator
from ingestion.parsers.documents import extract, SUPPORTED, PARSER_VERSION
from ingestion.structured_chunker import chunks_for

SCHEMA = '''
CREATE TABLE IF NOT EXISTS sources (
 source_id TEXT PRIMARY KEY, root TEXT NOT NULL, relative_source_path TEXT NOT NULL,
 content_sha256 TEXT, file_size INTEGER, modified_time INTEGER,
 parser_version TEXT, chunking_config_id TEXT, embedding_model_id TEXT,
 ingestion_status TEXT NOT NULL, last_successful_index_generation INTEGER,
 error TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
 vector_id INTEGER PRIMARY KEY AUTOINCREMENT, chunk_id TEXT NOT NULL UNIQUE,
 document_id TEXT NOT NULL, source_id TEXT NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
 source_path TEXT NOT NULL, text TEXT NOT NULL, location TEXT NOT NULL,
 embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_source ON chunks(source_id);
CREATE INDEX IF NOT EXISTS sources_root ON sources(root);
'''

ORDINALS = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth')
LOCATION = re.compile(r'\b(slide|page)\s*(?:number\s*)?#?\s*(\d+)\b|\b(\d+)(?:st|nd|rd|th)?\s+(slide|page)\b|\b(' + '|'.join(ORDINALS) + r')\s+(slide|page)\b', re.I)
STOPWORDS = frozenset('a an and are as at be by can describe did do does explain for from how in is it me of on or please the this to was what when where which who why with you'.split())


def hash_file(path, block=1024 * 1024):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(block), b''):
            digest.update(data)
    return digest.hexdigest()


class KnowledgeIndex:
    def __init__(self, project, embedder=None, model_path=None, *, target_tokens=192, overlap_tokens=24):
        self.project = Path(project).resolve()
        self.db_path = self.project / '.rag_index' / 'index.sqlite3'
        self.db_path.parent.mkdir(exist_ok=True)
        self.lock = None
        if embedder is not None:
            self.lock = (self.db_path.parent / 'writer.lock').open('a+b')
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.lock.close()
                raise RuntimeError('another RAG process is using this index') from None
        self.db = sqlite3.connect(self.db_path, timeout=30)
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript(SCHEMA)
        self.embedder = embedder
        self.model_path = Path(model_path) if model_path else self.project / 'embedder/models/bge-base-en-v1.5.gguf'
        self.model_id = hash_file(self.model_path) if embedder else None
        self.target_tokens, self.overlap_tokens = target_tokens, overlap_tokens
        self.config_id = f'token-chunks-v3:{target_tokens}:{overlap_tokens}'
        self.store = None
        self.vector_ids = array('q')
        self.generation = self.db.execute('SELECT COALESCE(MAX(last_successful_index_generation), 0) FROM sources').fetchone()[0]
        if embedder is not None:
            self._ensure_fts()

    def _ensure_fts(self):
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='chunks_fts'").fetchone():
            return
        # First-time backfill and maintenance triggers commit together for existing SQLite indexes.
        self.db.execute('BEGIN')
        with self.db:
            self.db.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(text, source_path, content='chunks', content_rowid='vector_id')")
            self.db.execute('''CREATE TRIGGER chunks_fts_insert AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid,text,source_path) VALUES(new.vector_id,new.text,new.source_path); END''')
            self.db.execute('''CREATE TRIGGER chunks_fts_delete AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts,rowid,text,source_path)
                VALUES('delete',old.vector_id,old.text,old.source_path); END''')
            self.db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")

    def close(self):
        self.db.close()
        if self.lock is not None:
            self.lock.close()

    def _replace(self, source_id, root, relative, digest, size, modified, status, chunks=(), embeddings=(), error=None):
        generation = self.generation + 1

        def records():
            for chunk, vector in zip(chunks, embeddings, strict=True):
                if not isinstance(vector, bytes) or len(vector) != 768 * 4:
                    raise ValueError('invalid packed embedding length')
                yield (chunk.id, chunk.document_id, source_id, chunk.metadata['source_path'],
                       chunk.text, json.dumps(chunk.metadata, ensure_ascii=False), vector)

        with self.db:
            self.db.execute('''INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(source_id) DO UPDATE SET
                root=excluded.root, relative_source_path=excluded.relative_source_path,
                content_sha256=excluded.content_sha256, file_size=excluded.file_size,
                modified_time=excluded.modified_time, parser_version=excluded.parser_version,
                chunking_config_id=excluded.chunking_config_id, embedding_model_id=excluded.embedding_model_id,
                ingestion_status=excluded.ingestion_status,
                last_successful_index_generation=excluded.last_successful_index_generation,
                error=excluded.error''',
                (source_id, root, relative, digest, size, modified, PARSER_VERSION,
                 self.config_id, self.model_id, status, generation if status in ('ingested', 'partial') else None, error))
            removed = self.db.execute('DELETE FROM chunks WHERE source_id=?', (source_id,)).rowcount
            self.db.executemany('''INSERT INTO chunks (chunk_id, document_id, source_id, source_path, text, location, embedding)
                VALUES (?,?,?,?,?,?,?)''', records())
        self.generation = generation
        if removed or chunks:
            self.store = None  # Never search a stale native snapshot, even if a later file fails.

    def _embed_chunks(self, chunks, source_id, cache, progress):
        reusable = dict(self.db.execute('''SELECT c.text,c.embedding FROM chunks c
            JOIN sources s ON c.source_id=s.source_id WHERE c.source_id=? AND s.embedding_model_id=?''',
            (source_id, self.model_id)))
        vectors = [None] * len(chunks)
        pending = {}
        for i, chunk in enumerate(chunks):
            vector = reusable.get(chunk.text, cache.get(chunk.text))
            if vector is not None:
                if len(vector) != 768 * 4:
                    raise ValueError('corrupt reusable embedding')
                vectors[i] = vector
                if progress:
                    progress.reuse(1)
            else:
                pending.setdefault(chunk.text, []).append(i)
        texts = list(pending)
        for start in range(0, len(texts), 32):
            batch_texts = texts[start:start + 32]
            batch = self.embedder.embed_batch_packed(batch_texts)
            for text, vector in zip(batch_texts, batch, strict=True):
                if len(vector) != 768 * 4:
                    raise ValueError('invalid packed embedding length')
                for i in pending[text]:
                    vectors[i] = vector
                if progress:
                    progress.batch(1)
                    progress.reuse(len(pending[text]) - 1)
                # ponytail: bounded sync-local reuse; persistent global cache only if measured useful.
                if len(text) <= 8192:
                    cache[text] = vector
                    cache.move_to_end(text)
                    if len(cache) > 4096:
                        cache.popitem(last=False)
        return vectors

    def sync(self, root, progress=None):
        if self.embedder is None:
            raise RuntimeError('native embedder required for ingestion')
        root = Path(root).resolve()
        if root == self.project:
            raise ValueError('refusing to ingest the RAG project root; use sources/ instead')
        if not root.is_dir():
            raise NotADirectoryError(root)
        root_key = str(root)
        config = IngestionConfig()
        scanner, validator = FileScanner(config), FileValidator(config)
        seen, counts = set(), {key: 0 for key in ('ingested', 'unchanged', 'skipped', 'unsupported', 'partial', 'failed', 'deleted')}
        cache = OrderedDict()
        if progress:
            progress.stage('discovery')
            started = time.monotonic()
            # Only paths are buffered (bounded by max_files); document contents still stream per file.
            paths = list(scanner.scan(root))
            progress.add_time('discovery', time.monotonic() - started)
            progress.set_file_total(len(paths))
        else:
            paths = scanner.scan(root)
        for path in paths:
            if progress:
                started = time.monotonic()
            relative = path.relative_to(root).as_posix()
            source_id = hashlib.sha256((root_key + '\0' + relative).encode()).hexdigest()
            seen.add(source_id)
            checked = validator.validate(path)
            old = self.db.execute('''SELECT content_sha256, parser_version, chunking_config_id,
                embedding_model_id, ingestion_status FROM sources WHERE source_id=?''', (source_id,)).fetchone()
            if not checked.accepted or path.suffix.lower() not in SUPPORTED:
                if progress:
                    progress.add_time('discovery', time.monotonic() - started)
                    progress.stage('indexing')
                    started = time.monotonic()
                status = 'skipped' if not checked.accepted else 'unsupported'
                self._replace(source_id, root_key, relative, None, checked.size_bytes, checked.modified_ns, status,
                              error=checked.reason if not checked.accepted else 'unsupported extension')
                counts[status] += 1
                if progress:
                    progress.add_time('indexing', time.monotonic() - started)
                    progress.count(files=1)
                continue
            try:
                digest = hash_file(path, config.hash_block_bytes)
                if progress:
                    progress.add_time('discovery', time.monotonic() - started)
                if old == (digest, PARSER_VERSION, self.config_id, self.model_id, 'ingested') or (
                    old == (digest, PARSER_VERSION, self.config_id, self.model_id, 'partial')):
                    counts['unchanged'] += 1
                    if progress:
                        progress.count(files=1)
                    continue
                if progress:
                    progress.stage('extraction')
                    started = time.monotonic()
                document = extract(path, relative, digest)
                if progress:
                    progress.add_time('extraction', time.monotonic() - started)
                    progress.count(pages=document.metadata['pdf_pages_extracted'])
                    progress.stage('chunking')
                    started = time.monotonic()
                document.id = source_id  # distinct roots can contain identical names and bytes
                chunks = chunks_for(document, self.embedder, target_tokens=self.target_tokens,
                                    overlap_tokens=self.overlap_tokens)
                if progress:
                    progress.add_time('chunking', time.monotonic() - started)
                    progress.count(chunks=len(chunks))
                    progress.embedding(len(chunks))
                    started = time.monotonic()
                vectors = self._embed_chunks(chunks, source_id, cache, progress)
                if progress:
                    progress.add_time('embedding', time.monotonic() - started)
                    progress.stage('indexing')
                    started = time.monotonic()
                if hash_file(path, config.hash_block_bytes) != digest:
                    raise ValueError('source changed during ingestion; retry')
                status = 'partial' if document.metadata.get('warnings') else 'ingested'
                self._replace(source_id, root_key, relative, digest, checked.size_bytes, checked.modified_ns,
                              status, chunks, vectors, '; '.join(document.metadata.get('warnings', [])[:10]) or None)
                if progress:
                    progress.add_time('indexing', time.monotonic() - started)
            except Exception as exc:
                status = 'failed'
                # Fail closed: changed/failed sources must not leave stale searchable chunks.
                if progress:
                    progress.stage('indexing')
                    started = time.monotonic()
                self._replace(source_id, root_key, relative, None, checked.size_bytes, checked.modified_ns,
                              status, error=f'{type(exc).__name__}: {exc}')
                if progress:
                    progress.add_time('indexing', time.monotonic() - started)
            counts[status] += 1
            if progress:
                progress.count(files=1)
            if status in ('failed', 'partial'):
                print(f'{status}: {relative}: {self.db.execute("SELECT error FROM sources WHERE source_id=?", (source_id,)).fetchone()[0]}')
        if progress:
            progress.stage('indexing')
            started = time.monotonic()
        old_ids = self.db.execute('SELECT source_id FROM sources WHERE root=?', (root_key,)).fetchall()
        with self.db:
            for (source_id,) in old_ids:
                if source_id not in seen:
                    self.db.execute('DELETE FROM chunks WHERE source_id=?', (source_id,))
                    self.db.execute('DELETE FROM sources WHERE source_id=?', (source_id,))
                    counts['deleted'] += 1
                    self.store = None
        if self.store is None:
            self.reload()
        if progress:
            progress.add_time('indexing', time.monotonic() - started)
            progress.finish()
        return counts

    def reload(self):
        import cpp_embedder
        self.store = None
        self.vector_ids = array('q')
        query = '''FROM chunks c JOIN sources s ON c.source_id=s.source_id
            WHERE s.embedding_model_id=? AND s.ingestion_status IN ('ingested', 'partial')'''
        size = self.db.execute('SELECT COUNT(*) ' + query, (self.model_id,)).fetchone()[0]
        cursor = self.db.execute('SELECT c.vector_id,c.embedding ' + query + ' ORDER BY c.vector_id', (self.model_id,))
        store = cpp_embedder.VectorStore(768, size)
        ids = array('q')
        while rows := cursor.fetchmany(256):
            for vector_id, blob in rows:
                if len(blob) != 768 * 4:
                    raise ValueError(f'corrupt embedding at vector_id {vector_id}')
                ids.append(vector_id)
            store.add_packed(b''.join(row[1] for row in rows))
        self.store, self.vector_ids = store, ids

    def search(self, query, top_k=3):
        if not query.strip() or self.embedder.token_count(query) > self.embedder.max_tokens:
            raise ValueError('query is empty or exceeds the native embedding token budget')
        if self.store is None:
            self.reload()
        results = self.store.search(self.embedder.embed(query), top_k=top_k)
        hits = []
        for i, score in results:
            row = self.db.execute('''SELECT c.vector_id,c.chunk_id,c.document_id,c.source_path,c.text,c.location,s.root
            FROM chunks c JOIN sources s ON c.source_id=s.source_id
            WHERE c.vector_id=?''', (self.vector_ids[i],)).fetchone()
            hits.append(dict(vector_id=row[0], chunk_id=row[1], document_id=row[2], source_path=row[3],
                             text=row[4], location=json.loads(row[5]), source_root=row[6], similarity=score))
        return hits

    def _passage(self, vector_id, budget=450):
        source_id, path, location, root = self.db.execute('''SELECT c.source_id,c.source_path,c.location,s.root
            FROM chunks c JOIN sources s ON c.source_id=s.source_id WHERE c.vector_id=?''', (vector_id,)).fetchone()
        location = json.loads(location)
        scope = next((key for key in ('slide', 'page') if key in location), None)
        if scope:
            rows = self.db.execute('''SELECT vector_id,text FROM chunks WHERE source_id=?
                AND json_extract(location,?)=? ORDER BY vector_id''',
                (source_id, f'$.{scope}', location[scope])).fetchall()
        else:
            # ponytail: local neighbor window; group other formats only when relevance tests justify it.
            rows = self.db.execute('''SELECT vector_id,text FROM chunks WHERE source_id=?
                AND vector_id BETWEEN ? AND ? ORDER BY vector_id''',
                (source_id, vector_id - 2, vector_id + 2)).fetchall()
        pos = next(i for i, row in enumerate(rows) if row[0] == vector_id)
        selected = list(rows if len(rows) <= 64 else rows[max(0, pos - 4):pos + 5])
        while len(selected) > 1 and self.embedder.token_count('\n'.join(row[1] for row in selected)) > budget:
            if abs(selected[0][0] - vector_id) >= abs(selected[-1][0] - vector_id):
                selected.pop(0)
            else:
                selected.pop()
        return dict(vector_id=vector_id, source_path=path, source_root=root, location=location,
                    text='\n'.join(row[1] for row in selected), partial=len(selected) < len(rows),
                    covered={row[0] for row in selected})

    def _choose_source(self, matches, query, label):
        if len(matches) > 1:
            named = [row for row in matches if re.search(r'(?<!\w)' + re.escape(Path(row[1]).name) + r'(?!\w)', query, re.I)]
            if len(named) != 1:
                raise ValueError(f'Multiple documents have {label}; include the filename.')
            return named[0]
        return matches[0] if matches else None

    def evidence(self, query, top_k=3):
        if not query.strip() or self.embedder.token_count(query) > self.embedder.max_tokens:
            raise ValueError('query is empty or exceeds the native embedding token budget')
        if top_k <= 0:
            return []
        if re.search(r'\b(?:last|final|highest)\s+(?:(?:indexed|available|pdf)\s+)?page\b', query, re.I):
            matches = self.db.execute('''SELECT c.source_id,c.source_path,MAX(json_extract(c.location,'$.page'))
                FROM chunks c JOIN sources s ON c.source_id=s.source_id
                WHERE s.embedding_model_id=? AND s.ingestion_status IN ('ingested','partial')
                AND json_extract(c.location,'$.page') IS NOT NULL
                GROUP BY c.source_id,c.source_path''', (self.model_id,)).fetchall()
            chosen = self._choose_source(matches, query, 'indexed pages')
            if not chosen:
                return []
            vector_id = self.db.execute('''SELECT vector_id FROM chunks WHERE source_id=?
                AND json_extract(location,'$.page')=? ORDER BY vector_id LIMIT 1''',
                (chosen[0], chosen[2])).fetchone()[0]
            passage = self._passage(vector_id)
            passage.pop('covered')
            passage['text'] = f'Last indexed page: {chosen[2]}.\n' + passage['text']
            return [passage]
        locator = LOCATION.search(query)
        if locator:
            scope = locator.group(1) or locator.group(4) or locator.group(6)
            number = (ORDINALS.index(locator.group(5).lower()) + 1 if locator.group(5)
                      else int(locator.group(2) or locator.group(3)))
            matches = self.db.execute('''SELECT c.source_id,c.source_path,MIN(c.vector_id) FROM chunks c
                JOIN sources s ON c.source_id=s.source_id WHERE s.embedding_model_id=?
                AND s.ingestion_status IN ('ingested','partial') AND json_extract(c.location,?)=?
                GROUP BY c.source_id,c.source_path ORDER BY MIN(c.vector_id)''',
                (self.model_id, f'$.{scope.lower()}', number)).fetchall()
            chosen = self._choose_source(matches, query, f'{scope.lower()} {number}')
            if not chosen:
                return []
            passage = self._passage(chosen[2], budget=800)
            passage.pop('covered')
            return [passage]

        terms = list(dict.fromkeys(word for word in re.findall(r'[^\W_]+', query.casefold())
                                   if len(word) > 2 and word not in STOPWORDS))[:8]
        lexical = []
        if terms:
            expression = ' OR '.join(f'"{term}"' for term in terms)
            lexical = [row[0] for row in self.db.execute('''SELECT chunks_fts.rowid FROM chunks_fts
                JOIN chunks c ON c.vector_id=chunks_fts.rowid JOIN sources s ON c.source_id=s.source_id
                WHERE chunks_fts MATCH ? AND s.embedding_model_id=? AND s.ingestion_status IN ('ingested','partial')
                ORDER BY bm25(chunks_fts) LIMIT 20''', (expression, self.model_id))]
        semantic = self.search(query, top_k=16)
        # ponytail: conservative uncalibrated fallback; tune on a real QA set before broadening.
        if not lexical and (not semantic or semantic[0]['similarity'] < .78):
            return []
        ranks = {hit['vector_id']: 1 / (i + 4) for i, hit in enumerate(semantic)}
        for i, vector_id in enumerate(lexical):
            ranks[vector_id] = ranks.get(vector_id, 0) + 2 / (i + 4)
        passages, covered = [], set()
        for vector_id in sorted(ranks, key=ranks.get, reverse=True):
            if vector_id in covered:
                continue
            passage = self._passage(vector_id)
            covered.update(passage.pop('covered'))
            passages.append(passage)
            if len(passages) == top_k:
                break
        if len(passages) > 1 and not re.search(r'\b(compare|versus|between)\b', query, re.I):
            words = re.findall(r'[^\W_]+', query.casefold())
            # ponytail: focus exact two-word matches; keep multiple passages for comparisons.
            if any(a not in STOPWORDS and b not in STOPWORDS and
                   f'{a} {b}' in passages[0]['text'].casefold() for a, b in zip(words, words[1:])):
                return passages[:1]
        return passages

    def status(self):
        rows = self.db.execute('''SELECT relative_source_path, ingestion_status, COUNT(c.vector_id), s.error
            FROM sources s LEFT JOIN chunks c ON s.source_id=c.source_id
            GROUP BY s.source_id ORDER BY relative_source_path''').fetchall()
        return rows

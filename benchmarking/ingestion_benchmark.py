"""Isolated before/after ingestion benchmark; never syncs the live sources/index."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
from io import StringIO

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--code-root', type=Path, default=ROOT)
parser.add_argument('--build-dir', type=Path, help='native build directory (default: code-root/embedder/build)')
parser.add_argument('--batch-tokens', type=int, help='override native token batch budget')
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--trials', type=int, default=3)
args = parser.parse_args()
if args.trials < 1:
    parser.error('--trials must be positive')
args.output.parent.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(args.code_root), str(args.build_dir or args.code_root / 'embedder/build')]
import cpp_embedder
from rag_backend.index import KnowledgeIndex, SIMILARITY_THRESHOLD, hash_file
from rag_backend.progress import Progress


model = ROOT / 'embedder/models/bge-base-en-v1.5.gguf'
t0 = time.perf_counter()
native = cpp_embedder.Embedder(str(model), **({'batch_tokens': args.batch_tokens} if args.batch_tokens else {}))
load_seconds = time.perf_counter() - t0
# Fixed public/example corpus plus a bounded CSV-shaped workload, not user financial data.
text = (ROOT / 'cat-facts.txt').read_text()
csv = 'date,company,open,close,volume\n' + ''.join(
    f'2025-01-{i % 28 + 1:02d},Example{i % 7},{100 + i},{101 + i},{10000 + i}\n'
    for i in range(96))
native.embed('warm-up embedding')
result = {'model_sha256': hash_file(model), 'load_s': load_seconds,
          'native_module': cpp_embedder.__file__, 'batch_tokens_override': args.batch_tokens,
          'python': sys.version, 'affinity': sorted(os.sched_getaffinity(0)),
          'max_tokens': native.max_tokens, 'trials': []}
for trial in range(args.trials):
    with tempfile.TemporaryDirectory(prefix='rag-benchmark-') as tmp:
        project = Path(tmp)
        sources = project / 'sources'
        sources.mkdir()
        (sources / 'facts.txt').write_text(text)
        (sources / 'prices.csv').write_text(csv)
        index = KnowledgeIndex(project, native, model)
        progress = Progress(StringIO())
        t0 = time.perf_counter()
        counts = index.sync(sources, progress=progress)
        fresh = time.perf_counter() - t0
        rows = list(index.db.execute('SELECT source_path,text,location,embedding FROM chunks ORDER BY source_path,vector_id'))
        semantic = hashlib.sha256(json.dumps([r[:3] for r in rows],ensure_ascii=False).encode()).hexdigest()
        blob_hash = hashlib.sha256(b''.join(r[3] for r in rows)).hexdigest()
        t0 = time.perf_counter()
        unchanged = index.sync(sources)
        unchanged_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        index.reload()
        reload_s = time.perf_counter() - t0
        queries = ['How many teeth does an adult cat have?', 'How long do cats sleep?', 'Example3 close volume']
        assert index.store is not None
        retrievals = []
        for q in queries:
            vector = native.embed(q)
            t0 = time.perf_counter()
            candidates = index.store.search(vector, SIMILARITY_THRESHOLD)
            scan_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            hits = index.search(q)
            retrievals.append(dict(query=q, candidates=len(candidates), scan_s=scan_s,
                                   full_search_s=time.perf_counter() - t0, returned=len(hits)))
        (sources / 'facts.txt').write_text(text + '\n\nA new isolated benchmark paragraph about orbital mechanics.\n')
        progress2 = Progress(StringIO())
        t0 = time.perf_counter()
        changed = index.sync(sources, progress=progress2)
        changed_s = time.perf_counter() - t0
        assert counts['ingested'] == 2 and unchanged['unchanged'] == 2 and changed['ingested'] == 1
        result['trials'].append(dict(fresh_s=fresh, unchanged_s=unchanged_s, reload_s=reload_s,
            edited_s=changed_s, chunks=len(rows), stages=progress.times, edit_stages=progress2.times,
            embedded=progress.embedded, reused=getattr(progress, 'reused', 0),
            edit_embedded=progress2.embedded, edit_reused=getattr(progress2, 'reused', 0),
            semantic_sha256=semantic, vectors_sha256=blob_hash, retrievals=retrievals))
        if trial == 0:
            args.output.with_suffix('.vectors').write_bytes(b''.join(r[3] for r in rows))
        index.close()
        args.output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result['trials'][-1], default=str),flush=True)
result['median'] = {key: statistics.median(t[key] for t in result['trials'])
                    for key in ('fresh_s','unchanged_s','reload_s','edited_s')}
args.output.write_text(json.dumps(result,indent=2)+'\n')
print('MEDIANS',json.dumps(result['median']),flush=True)

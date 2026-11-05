"""Deterministic native cosine/threshold checks without a GGUF download."""
import math
import os
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'embedder' / os.environ.get('RAG_EMBEDDER_BUILD', 'build')))
import cpp_embedder
sys.path.insert(0, str(ROOT))
import main as app


def check():
    store = cpp_embedder.VectorStore(2)
    query = [1.0, 0.0]
    assert store.search(query, .667) == []
    threshold = struct.unpack('<f', struct.pack('<f', .667))[0]
    below = struct.unpack('<f', struct.pack('<I', struct.unpack('<I', struct.pack('<f', threshold))[0] - 1))[0]
    scores = [below, threshold, 1.0, .8, .8, -.5]
    for value in scores:
        vector = [value, math.sqrt(1 - value * value)]
        assert math.isclose(math.hypot(*vector), 1.0, abs_tol=1e-6)
        store.add(vector)
    hits = store.search(query, .667)
    assert [i for i, _ in hits] == [2, 3, 4, 1], hits  # sorted; equal-score ties by insertion order
    assert hits[-1][1] == threshold and 0 not in [i for i, _ in hits]
    assert len(store.search(query, 1.0)) == 1
    assert len(store.search(query, .9)) == 1
    assert len(store.search(query, -.99)) == len(scores)
    assert len(store.search(query, -.5)) == len(scores)
    assert store.search(query, .667) == hits
    bulk = cpp_embedder.VectorStore(2)
    for _ in range(250):
        bulk.add(query)
    assert len(bulk.search(query, .667)) == 250
    for i, score in hits:
        reference = sum(a * b for a, b in zip(query, [scores[i], math.sqrt(1 - scores[i] ** 2)]))
        assert math.isclose(score, reference, rel_tol=1e-6)
    for invalid in (float('nan'), float('inf'), 1.1, -1.1):
        try:
            store.search(query, invalid)
            raise AssertionError('invalid threshold accepted')
        except ValueError:
            pass
    for invalid in ([1.0], [0.0, 0.0], [float('nan'), 0.0]):
        try:
            store.search(invalid, .667)
            raise AssertionError('invalid query accepted')
        except ValueError:
            pass
    tokenizer = app.generation_tokenizer()
    hits = [dict(text=f'alpha{i} ' * 40, source_root='/src', source_path=f'file{i}.pdf',
                 location={'page': i}, similarity=.9 - i / 100) for i in range(20)]
    hits.insert(1, dict(hits[0]))
    packed = app.pack_context('alpha question', hits, tokenizer, model_context=1600)
    prompt, used, tokens, omitted, duplicates = packed
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)
    assert 0 < len(used) < 20 and used[0] == hits[0]
    assert omitted == len(hits) - duplicates - len(used) and duplicates == 1
    assert tokens == count(prompt.split('Retrieved context:\n', 1)[1].split('\n\nUser question:', 1)[0])
    assert tokens <= app.MAX_CONTEXT_TOKENS
    assert count(prompt) + app.TEMPLATE_TOKENS + app.RESPONSE_TOKENS <= 1600
    refs = re.findall(r'^\[(\d+)\]', prompt, re.M)
    assert refs == [str(i) for i in range(1, len(used) + 1)]
    assert app.answer(app.pack_context('alpha', [], tokenizer), lambda **kwargs: 1) == app.NO_EVIDENCE
    assert app.answer(packed, lambda **kwargs: {'message': {'content': '[999]'}}).startswith('No cited answer')
    try:
        app.pack_context('alpha', hits, tokenizer, model_context=100)
        raise AssertionError('undersized context accepted')
    except ValueError:
        pass
    print('native threshold scan: zero/one/many/all, exact boundary, sorting/ties, cosine PASS')
    print('token-budgeted context: labels, metadata, dedup, omissions, valid citation mapping PASS')


if __name__ == '__main__':
    check()

"""Small native-backed integration check; all sample data lives in a temporary directory."""
import sys
import tempfile
import math
import os
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'embedder' / os.environ.get('RAG_EMBEDDER_BUILD', 'build')))
sys.path.insert(0, str(ROOT))

import cpp_embedder
import main as app
from rag_backend.index import KnowledgeIndex
from rag_backend.progress import Progress
from ingestion.schema import Document as SourceDocument, Element
from ingestion.structured_chunker import chunks_for


def check():
    from docx import Document
    from openpyxl import Workbook
    from pptx import Presentation
    import fitz

    model = ROOT / 'embedder/models/bge-base-en-v1.5.gguf'
    native = cpp_embedder.Embedder(str(model), batch_tokens=int(os.environ.get('RAG_EMBED_BATCH_TOKENS', 512)))
    assert native.max_tokens == 256, native.max_tokens
    samples = ['short sentence', 'cat ' * 100, 'a ' * 254] * 4
    assert native.token_count(samples[2]) == 256
    vectors = native.embed_batch(samples)
    packed = native.embed_batch_packed(samples)
    assert len(vectors) == len(packed) == len(samples)
    for vector, blob in zip(vectors, packed):
        assert struct.pack('<768f', *vector) == blob
        assert abs(sum(x * x for x in vector) - 1) < 1e-5 and all(map(math.isfinite, vector))
    store = cpp_embedder.VectorStore(768)
    store.add_packed(b''.join(packed))
    assert store.size == len(samples) and store.search(vectors[0], .667)[0][1] > .999
    for bad in ('', 'a ' * 255):
        for method in (native.embed, lambda text: native.embed_batch([text]), lambda text: native.embed_batch_packed([text])):
            try:
                method(bad)
                raise AssertionError('invalid native input accepted')
            except ValueError:
                pass
    assert native.embed_batch([]) == native.embed_batch_packed([]) == []
    try:
        store.add_packed(b'bad')
        raise AssertionError('invalid packed dimension accepted')
    except ValueError:
        pass
    with ThreadPoolExecutor(2) as pool:
        concurrent = list(pool.map(native.embed, samples[:2]))
    assert concurrent == [native.embed(text) for text in samples[:2]]
    class CountingTokenizer:
        max_tokens = native.max_tokens
        chars = 0
        def token_count(self, text):
            self.chars += len(text)
            return native.token_count(text)
    tokenizer = CountingTokenizer()
    long_text = 'a ' * 14000
    chunks = chunks_for(SourceDocument('d', 'long.txt', 'hash', [Element('e', 'paragraph', long_text, {})]), tokenizer)
    assert len(chunks) == 84 and all(c.token_count <= 192 for c in chunks)
    assert chunks[0].text == ' '.join(['a'] * 190)
    assert tokenizer.chars < 20 * len(long_text), tokenizer.chars
    with tempfile.TemporaryDirectory(prefix='rag-ingestion-') as temp:
        project = Path(temp)
        sources = project / 'sources'
        sources.mkdir()
        (sources / 'notes.txt').write_text('The secret launch codename is Glacier.\n\nThe project is ready.', encoding='utf-8')
        (sources / 'notes.md').write_text('# Research\n\nMarine robots collect samples.', encoding='utf-8')
        (sources / 'table.csv').write_text('name,city\nAlice,Oslo\n', encoding='utf-8')
        (sources / 'data.jsonl').write_text('{"topic":"orbital dynamics"}\n', encoding='utf-8')
        (sources / 'page.html').write_text('<h1>Briefing</h1><p>Solar flare forecast.</p><table><tr><th>name</th><th>city</th></tr><tr><td>Bob</td><td>Rome</td></tr></table><script>malicious()</script>', encoding='utf-8')
        (sources / 'config.xml').write_text('<root><entry>Magnetic resonance</entry></root>', encoding='utf-8')
        (sources / 'code.cpp').write_text('// quasar engine\nint main() { return 0; }\n', encoding='utf-8')
        (sources / 'unknown.bin').write_bytes(b'not a document')
        word = Document()
        word.add_heading('Acquisition', 1)
        word.add_paragraph('The telescope proposal was approved.')
        word.save(sources / 'report.docx')
        sheet = Workbook()
        sheet.active.title = 'Revenue'
        sheet.active.append(['company', 'amount'])
        sheet.active.append(['Northstar', 4200])
        sheet.save(sources / 'finances.xlsx')
        pdf = fitz.open()
        page = pdf.new_page()
        page.insert_text((50, 50), 'A comet passed the observatory.')
        pdf.save(sources / 'report.pdf')
        pdf.close()
        slides = Presentation()
        slide = slides.slides.add_slide(slides.slide_layouts[1])
        slide.shapes.title.text = 'Pulsar experiment'
        slides.save(sources / 'presentation.pptx')
        index = KnowledgeIndex(project, native, model)
        try:
            index.sync(project)
            raise AssertionError('project-root scan was accepted')
        except ValueError as exc:
            assert 'sources/' in str(exc)
        output = StringIO()
        progress = Progress(output)
        first = index.sync(sources, progress=progress)
        assert progress.file_total == 12 and progress.files == 12
        assert progress.pages == 1 and progress.embedded == index.store.size
        assert {'discovery', 'extraction', 'chunking', 'embedding', 'indexing'} <= progress.seen
        assert 'Stages:' in output.getvalue() and '12/12 files (100% processed)' in output.getvalue()
        assert first['ingested'] == 11 and first['unsupported'] == 1, first
        assert index.store.size >= 11
        assert any('Glacier' in h['text'] and h['source_path'] == 'notes.txt' for h in index.search('What is the secret launch codename?'))
        for question, filename in [('comet observatory', 'report.pdf'),
                                   ('Northstar company amount', 'finances.xlsx'),
                                   ('telescope proposal approved', 'report.docx')]:
            assert any(h['source_path'] == filename and h['source_root'] == str(sources)
                       for h in index.search(question)), (question, filename)
        try:
            index.search('research ' * 400)
            raise AssertionError('overlong query was accepted')
        except ValueError:
            pass
        rows = index.db.execute('SELECT source_path,location FROM chunks').fetchall()
        assert any(p == 'report.pdf' and '"page": 1' in m for p, m in rows)
        assert any(p == 'finances.xlsx' and '"sheet": "Revenue"' in m for p, m in rows)
        assert any(p == 'report.docx' and '"section": "Acquisition"' in m for p, m in rows)
        assert any(p == 'table.csv' and '"row": 2' in m for p, m in rows)
        assert not any('malicious()' in t for (t,) in index.db.execute('SELECT text FROM chunks'))
        assert list(index.db.execute("SELECT 1 FROM chunks WHERE source_path='page.html' AND text LIKE '%name: Bob | city: Rome%'"))
        assert any('\n' in t for (t,) in index.db.execute("SELECT text FROM chunks WHERE source_path='code.cpp'"))
        class CountingEmbedder:
            calls = 0
            def __getattr__(self, key):
                return getattr(native, key)
            def embed_batch_packed(self, texts):
                self.calls += 1
                return native.embed_batch_packed(texts)
        counter = CountingEmbedder()
        index.embedder = counter
        snapshot = index.store
        before = [r[0] for r in index.db.execute('SELECT vector_id FROM chunks ORDER BY vector_id')]
        second = index.sync(sources)
        after = [r[0] for r in index.db.execute('SELECT vector_id FROM chunks ORDER BY vector_id')]
        assert second['unchanged'] == 11 and before == after and counter.calls == 0, second
        assert index.store is snapshot
        (sources / 'notes.txt').write_text('New codename is Summit.', encoding='utf-8')
        third = index.sync(sources)
        assert third['ingested'] == 1 and third['unchanged'] == 10, third
        assert counter.calls > 0
        assert not list(index.db.execute("SELECT text FROM chunks WHERE text LIKE '%Glacier%'"))
        assert any('Summit' in h['text'] for h in index.search('What is the new codename?'))
        (sources / 'notes.txt').unlink()
        fourth = index.sync(sources)
        assert fourth['deleted'] == 1
        assert not list(index.db.execute("SELECT text FROM chunks WHERE text LIKE '%Summit%'"))
        saved_pdf = (sources / 'report.pdf').read_bytes()
        (sources / 'report.pdf').write_bytes(b'not a pdf')
        failed = index.sync(sources)
        assert failed['failed'] == 1 and not list(index.db.execute("SELECT 1 FROM chunks WHERE source_path='report.pdf'"))
        (sources / 'report.pdf').write_bytes(saved_pdf)
        recovered = index.sync(sources)
        assert recovered['ingested'] == 1 and list(index.db.execute("SELECT 1 FROM chunks WHERE source_path='report.pdf'"))
        count = index.store.size
        index.close()
        index = KnowledgeIndex(project, native, model)
        index.reload()
        assert index.store.size == count and index.search('A comet passed the observatory.')
        index.close()
        print('native ingestion: extraction, provenance, skip, update, delete, failure/retry, restart PASS', first, second, third, fourth, failed, recovered)

    with tempfile.TemporaryDirectory(prefix='rag-reuse-') as temp:
        project = Path(temp)
        sources = project / 'sources'
        sources.mkdir()
        path = sources / 'a.txt'
        path.write_text('Stable paragraph.\n\nStable paragraph.\n\nOriginal paragraph.')
        (sources / 'b.txt').write_text('Stable paragraph.')
        index = KnowledgeIndex(project, native, model)
        p = Progress(StringIO())
        assert index.sync(sources, p)['ingested'] == 2
        assert (p.embedded, p.reused, index.store.size) == (2, 2, 4)
        stable_blob = index.db.execute("SELECT embedding FROM chunks WHERE text='Stable paragraph.'").fetchone()[0]
        index.close()
        index = KnowledgeIndex(project, native, model)  # Reuse survives a process/index restart.
        info = path.stat()
        path.write_text('Stable paragraph.\n\nStable paragraph.\n\nModified paragraph.')
        assert path.stat().st_size == info.st_size
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        p = Progress(StringIO())
        assert index.sync(sources, p)['ingested'] == 1
        assert (p.embedded, p.reused) == (1, 2)
        assert index.db.execute("SELECT embedding FROM chunks WHERE text='Stable paragraph.'").fetchone()[0] == stable_blob
        assert not index.db.execute("SELECT 1 FROM chunks WHERE text='Original paragraph.'").fetchone()
        # Model identity mismatch must not reuse stored vectors.
        with index.db:
            index.db.execute("UPDATE sources SET embedding_model_id='different-model' WHERE relative_source_path='a.txt'")
        p = Progress(StringIO())
        index.sync(sources, p)
        assert (p.embedded, p.reused) == (2, 1)
        # Transaction failure cannot leave a half-written source.
        index.db.execute("CREATE TEMP TRIGGER reject_chunks BEFORE INSERT ON chunks BEGIN SELECT RAISE(ABORT, 'test insertion failure'); END")
        path.write_text('Fresh content after a write failure.')
        failed = index.sync(sources)
        assert failed['failed'] == 1
        assert index.db.execute("SELECT COUNT(*) FROM chunks WHERE source_path='a.txt'").fetchone()[0] == 0
        assert index.store.size == 1  # Other source remains, failed source is intentionally invalidated.
        index.db.execute('DROP TRIGGER reject_chunks')
        assert index.sync(sources)['ingested'] == 1
        # Committed updates before an interrupted scan must invalidate the old native snapshot.
        path.write_text('Committed before scanner failure.')
        def interrupted(_self, _root):
            yield path
            raise OSError('test scan failure')
        with patch('rag_backend.index.FileScanner.scan', interrupted):
            try:
                index.sync(sources)
                raise AssertionError('scanner failure swallowed')
            except OSError:
                pass
        assert index.store is None
        assert any('Committed before' in hit['text'] for hit in index.search('scanner failure'))
        # Root-scoped deletions and globally distinct source identities.
        other = project / 'other'
        other.mkdir()
        (other / 'b.txt').write_text('Stable paragraph.')
        index.sync(other)
        assert index.db.execute("SELECT COUNT(DISTINCT chunk_id) FROM chunks WHERE source_path='b.txt'").fetchone()[0] == 2
        (sources / 'b.txt').unlink()
        assert index.sync(sources)['deleted'] == 1
        assert index.db.execute('SELECT COUNT(*) FROM sources WHERE root=?', (str(other),)).fetchone()[0] == 1
        assert index.db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert not list(index.db.execute('PRAGMA foreign_key_check'))
        index.close()
        print('native packed/batch/concurrency; reuse/dedup/model identity/rollback/interruption/cross-root PASS')

    with tempfile.TemporaryDirectory(prefix='rag-quality-') as temp:
        project = Path(temp)
        sources = project / 'sources'
        sources.mkdir()
        deck = Presentation()
        for number in range(1, 8):
            slide = deck.slides.add_slide(deck.slide_layouts[6])
            texts = {
                3: ['THE GAP', 'Storage Is Not Skill', 'Sessions record what happened.',
                    'Opportunity: turn repeated engineering experience into reusable procedures.'],
                4: ['HOW IT WORKS', 'Key Technologies',
                    'Python, Pydantic, Typer; SQLite/FTS5; Tree-sitter; SentenceTransformers.'],
                7: ['HOW IT WORKS', 'Group Similar Problems', 'Clustering',
                    'HDBSCAN / agglomerative clustering'],
            }.get(number, ['HOW IT WORKS', f'Unrelated phase {number}'])
            for text in texts:
                slide.shapes.add_textbox(0, 0, 1000000, 100000).text = text
        deck.save(sources / 'deck.pptx')
        (sources / 'notes.txt').write_text('The secret launch codename is Glacier.\n\nThe telescope observes comets.')
        index = KnowledgeIndex(project, native, model)
        assert index.sync(sources)['ingested'] == 2
        assert any(h['location'].get('slide') == 3 for h in index.search('Storage Is Not Skill'))
        assert any('Pydantic' in h['text'] for h in index.search('Python Pydantic Typer SQLite technologies'))
        assert any('HDBSCAN' in h['text'] for h in index.search('HDBSCAN agglomerative clustering'))
        assert any('Glacier' in h['text'] for h in index.search('secret launch codename Glacier'))
        hits = index.search('HDBSCAN clustering')
        tokenizer = app.generation_tokenizer()
        assert app.answer(app.pack_context('lol', [], tokenizer), lambda **kwargs: 1) == app.NO_EVIDENCE
        packed = app.pack_context('clustering', hits, tokenizer)
        def inspect_prompt(**kwargs):
            assert len(kwargs['messages']) == 1 and kwargs['messages'][0]['role'] == 'user'
            prompt = kwargs['messages'][0]['content']
            assert 'synthesize it into a clear answer' in prompt
            assert 'Retrieved context:' in prompt and 'HDBSCAN' in prompt
            assert 'User question:\nclustering' in prompt
            return {'message': {'content': 'HDBSCAN [1].'}}
        assert app.answer(packed, inspect_prompt) == 'HDBSCAN [1].'
        assert app.answer(packed, lambda **kwargs: {'message': {'content': 'HDBSCAN [1].'}}) == 'HDBSCAN [1].'
        assert app.answer(packed, lambda **kwargs: {'message': {'content': 'HDBSCAN'}}).startswith('HDBSCAN\n\n(Uncited response;')
        assert app.answer(packed, lambda **kwargs: {'message': {'content': app.NO_EVIDENCE}}) == app.NO_EVIDENCE
        invalid = 'HDBSCAN [99].'
        assert app.answer(packed, lambda **kwargs: {'message': {'content': invalid}}).startswith('No cited answer')
        shutil.copy2(sources / 'deck.pptx', sources / 'other.pptx')
        assert index.sync(sources)['ingested'] == 1
        assert any(h['source_path'] == 'deck.pptx' for h in index.search('reusable procedures'))
        (sources / 'other.pptx').unlink()
        assert index.sync(sources)['deleted'] == 1
        index.close()
        index = KnowledgeIndex(project, native, model)
        assert index.search('Key technologies')
        (sources / 'deck.pptx').unlink()
        assert index.sync(sources)['deleted'] == 1
        assert not any(h['source_path'] == 'deck.pptx' for h in index.search('Key technologies'))
        index.close()
        index = KnowledgeIndex(project, native, model)
        assert any('Glacier' in h['text'] for h in index.search('launch codename Glacier'))
        assert index.db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        index.close()
        print('PPTX/text cosine retrieval, citations, restart/delete PASS')

    with tempfile.TemporaryDirectory(prefix='rag-long-pdf-') as temp:
        project = Path(temp)
        sources = project / 'sources'
        sources.mkdir()
        pdf = fitz.open()
        for _ in range(1002):
            pdf.new_page()
        pdf[0].insert_text((50, 50), 'Beginning of the long report.')
        pdf[1001].insert_text((50, 50), 'Final appendix discusses dynamic programming.')
        pdf.save(sources / 'large.pdf')
        pdf.close()
        index = KnowledgeIndex(project, native, model)
        assert index.sync(sources)['partial'] == 1
        assert index.store.size == 2
        assert any('dynamic programming' in h['text'] and h['location'].get('page') == 1002
                   for h in index.search('dynamic programming final appendix'))
        index.close()
        print('1002-page PDF sparse extraction and late-page retrieval PASS')


if __name__ == '__main__':
    check()

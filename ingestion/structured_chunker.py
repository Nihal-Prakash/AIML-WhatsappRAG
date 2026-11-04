"""Source-aware token-bounded chunks using the native GGUF tokenizer."""
from hashlib import sha256
from functools import lru_cache

from ingestion.schema import Chunk
from ingestion.validation import validate_chunk_links


def chunks_for(document, embedder, *, target_tokens=192, overlap_tokens=24):
    budget = min(target_tokens, embedder.max_tokens)
    if budget < 16 or not 0 <= overlap_tokens < budget:
        raise ValueError('invalid token chunk budget/overlap')
    chunks = []
    section = ''
    previous = ''
    cached_count = lru_cache(maxsize=128)(embedder.token_count)

    def count(text):
        # Bound retained text as well as entry count; oversized inputs are not cached.
        return cached_count(text) if len(text) <= 8192 else embedder.token_count(text)

    def emit(text, element, location):
        token_count = count(text)
        if token_count > budget:
            raise ValueError('chunk exceeds native tokenizer budget')
        index = len(chunks)
        identity = f'{document.id}|{document.file_hash}|{index}|{element.id}|{text}'
        chunks.append(Chunk(id=sha256(identity.encode()).hexdigest(), document_id=document.id,
                            text=text, token_count=token_count,
                            element_ids=[element.id], metadata={'source_path': document.source, **location}))
        if len(chunks) > 5000:
            raise ValueError('chunk limit exceeded')

    for element in document.elements:
        if element.kind == 'heading':
            section = element.text
            previous = ''
            continue
        prefix = f'{section}\n' if section else ''
        if prefix and count(prefix) >= budget // 2:
            prefix = ''
        location = dict(element.location)
        if section:
            location['section'] = section
        segments = [(element.text, location)]
        if element.kind == 'table_row' and count(prefix + element.text) > budget:
            segments = [(cell, location) for cell in element.text.split(' | ')]
        elif element.kind == 'code' and count(prefix + element.text) > budget:
            segments = []
            lines = element.text.splitlines(keepends=True)
            start_line = location.get('line_start', 1)
            for offset, line in enumerate(lines):
                if segments and count(prefix + segments[-1][0] + line) <= budget:
                    segments[-1] = (segments[-1][0] + line, {**segments[-1][1], 'line_end': start_line + offset})
                else:
                    segments.append((line, {**location, 'line_start': start_line + offset, 'line_end': start_line + offset}))
        for segment, segment_location in segments:
            if count(prefix + segment) <= budget:
                emit(prefix + segment, element, segment_location)
                continue
            words = segment.split()
            start = 0
            # Split oversized cells with the column label repeated on every part.
            label = segment.split(':', 1)[0] + ': ' if element.kind == 'table_row' and ':' in segment else ''
            if label:
                words = segment[len(label):].split()
            previous = ''
            while start < len(words):
                lo, hi, best = start + 1, start + 1, start
                context = previous if start > 0 else ''
                # Bound the search locally rather than retokenizing the remaining document.
                while hi < len(words) and count(prefix + label + context + ' '.join(words[start:hi])) <= budget:
                    best, lo = hi, hi + 1
                    hi = min(len(words), start + 2 * (hi - start))
                while lo <= hi:
                    mid = (lo + hi) // 2
                    candidate = prefix + label + context + ' '.join(words[start:mid])
                    if count(candidate) <= budget:
                        best, lo = mid, mid + 1
                    else:
                        hi = mid - 1
                if best == start and context:
                    previous = ''
                    continue
                if best == start:
                    raise ValueError('single token unit exceeds chunk budget')
                emit(prefix + label + context + ' '.join(words[start:best]), element, segment_location)
                # ponytail: word overlap only for oversized elements; token-level if recall suffers.
                previous = ''
                for word in reversed(words[start:best]):
                    candidate = word + ' ' + previous
                    if count(candidate) > overlap_tokens:
                        break
                    previous = candidate
                start = best
    if not chunks:
        for element in document.elements:
            if element.kind == 'heading':
                emit(element.text, element, {**element.location, 'section': element.text})
        if not chunks:
            raise ValueError('no chunks produced')
    validate_chunk_links(document, chunks)
    return chunks

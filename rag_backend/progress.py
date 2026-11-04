"""Throttled ingestion status; no I/O on embedding's native hot path."""
import sys
import time


class Progress:
    def __init__(self, stream=None):
        self.stream = stream if stream is not None else sys.stderr
        self.tty = self.stream.isatty()
        self.started = time.monotonic()
        self.last_print = self.started - 2
        self.stage_name = ''
        self.seen = set()
        self.times = {name: 0.0 for name in ('model', 'discovery', 'extraction', 'chunking', 'embedding', 'indexing')}
        self.files = self.pages = self.chunks = self.embedded = 0
        self.reused = 0
        self.file_total = None
        self.current_total = self.current_done = 0
        self.current_embedded = 0
        self.embedding_started = 0.0
        self.width = 0

    def stage(self, name):
        self.stage_name = name
        first = name not in self.seen
        self.seen.add(name)
        self._print(force=first)

    def add_time(self, name, seconds):
        self.times[name] += seconds

    def set_file_total(self, total):
        self.file_total = total
        self._print()

    def count(self, *, files=0, pages=0, chunks=0):
        self.files += files
        self.pages += pages
        self.chunks += chunks
        self._print()

    def embedding(self, total):
        self.current_total = total
        self.current_done = 0
        self.current_embedded = 0
        self.embedding_started = time.monotonic()
        self.stage('embedding')

    def batch(self, count):
        self.current_done += count
        self.current_embedded += count
        self.embedded += count
        self._print()

    def reuse(self, count):
        self.current_done += count
        self.reused += count
        self._print()

    def _print(self, *, force=False):
        now = time.monotonic()
        if not force and now - self.last_print < 2:
            return
        self.last_print = now
        files = (f'{self.files}/{self.file_total} '
                 f'({100 * self.files / self.file_total:.1f}% files)') if self.file_total else f'{self.files}'
        line = (f'{self.stage_name}: files {files}, PDF pages {self.pages}, '
                f'chunks {self.chunks}, embedded {self.embedded}, reused {self.reused} | {now - self.started:.1f}s')
        if self.stage_name == 'embedding' and self.current_total and self.current_done:
            elapsed = now - self.embedding_started
            line += f' | current file {100 * self.current_done / self.current_total:.0f}% chunks'
            if elapsed >= 2:
                line += f' | {self.current_embedded / elapsed:.1f} embedded/s'
            if elapsed >= 4 and self.current_embedded >= max(16, self.current_total // 4):
                remaining = (self.current_total - self.current_done) * elapsed / self.current_embedded
                if remaining > 0:
                    line += f' | file ETA {remaining:.0f}s'
        if self.tty:
            self.stream.write('\r' + line + ' ' * max(0, self.width - len(line)))
            self.width = len(line)
        else:
            self.stream.write(line + '\n')
        self.stream.flush()

    def finish(self):
        if self.tty:
            self.stream.write('\r' + ' ' * self.width + '\r')
        total = time.monotonic() - self.started
        file_total = self.file_total if self.file_total is not None else self.files
        summary = (f'Done: {self.files}/{file_total} files (100% processed), {self.pages} PDF pages, '
                   f'{self.chunks} chunks, {self.embedded} embedded, {self.reused} reused | {total:.1f}s '
                   f'({self.files / total:.1f} files/s')
        if self.times['embedding']:
            summary += f', {self.embedded / self.times["embedding"]:.1f} chunks/s'
        summary += ')'
        self.stream.write(summary + '\n')
        self.stream.write('Stages: ' + ', '.join(f'{name} {seconds:.2f}s' for name, seconds in self.times.items()) + '\n')
        self.stream.flush()

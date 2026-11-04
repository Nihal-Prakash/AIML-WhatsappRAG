"""Deterministic extractors; no document code, links, or macros are executed."""
import csv
import json
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

from ingestion.schema import Document, Element
from .base import MalformedDocumentError, EncryptedDocumentError, UnsupportedDocumentError

TEXT = {'.txt', '.log', '.md', '.markdown', '.py', '.cpp', '.cc', '.c', '.h', '.hpp', '.rs', '.js', '.ts', '.tsx', '.jsx', '.java', '.go', '.sh', '.sql', '.css', '.yaml', '.yml', '.toml'}
FORMAT_REGISTRY = {ext: 'text' for ext in TEXT}
FORMAT_REGISTRY.update({ext: kind for kind, extensions in {
    'table': ('.csv', '.tsv'), 'jsonl': ('.jsonl',), 'json': ('.json',),
    'html': ('.html', '.htm'), 'xml': ('.xml',), 'pdf': ('.pdf',),
    'office': ('.docx', '.xlsx', '.pptx'),
}.items() for ext in extensions})
SUPPORTED = frozenset(FORMAT_REGISTRY)
PARSER_VERSION = '4'
MAX_ELEMENTS = 20_000


def checked_zip(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) > 2000 or sum(m.file_size for m in members) > 128 * 1024 * 1024:
            raise ValueError('archive member/extraction limit exceeded')
        if any(m.flag_bits & 1 for m in members):
            raise EncryptedDocumentError(path, 'encrypted archive')


class Blocks(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks = []
        self.tag = None
        self.parts = []
        self.hidden = 0
        self.headers = []
        self.row_is_header = False

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'):
            self.hidden += 1
        if not self.hidden and tag in ('h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'li', 'tr', 'pre'):
            self.flush()
            self.tag = tag
            if tag == 'tr':
                self.row_is_header = False
        elif not self.hidden and tag in ('td', 'th') and self.tag == 'tr':
            if self.parts:
                self.parts.append(' | ')
            self.row_is_header |= tag == 'th'

    def handle_endtag(self, tag):
        if tag in ('script', 'style') and self.hidden:
            self.hidden -= 1
        if tag == self.tag:
            self.flush()

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)

    def flush(self):
        text = ' '.join(''.join(self.parts).split())
        if text:
            kind = 'heading' if self.tag and self.tag.startswith('h') else 'paragraph'
            if self.tag == 'tr':
                values = text.split(' | ')
                if self.row_is_header:
                    self.headers = values
                elif self.headers:
                    text = ' | '.join(f'{h}: {v}' for h, v in zip(self.headers, values))
                kind = 'table_row'
            self.blocks.append((kind, text, {}))
        self.parts, self.tag = [], None


def extract(path: Path, relative_path: str, digest: str) -> Document:
    suffix = path.suffix.lower()
    kind = FORMAT_REGISTRY.get(suffix)
    if kind is None:
        raise UnsupportedDocumentError(path, f'unsupported extension: {suffix}')
    blocks: list[tuple[str, str, dict]] = []
    warnings = []
    pdf_pages_extracted = 0

    def add(kind, text, location=None):
        text = text.replace('\r\n', '\n').replace('\r', '\n').strip()
        if text:
            if len(blocks) >= MAX_ELEMENTS:
                raise ValueError('document element limit exceeded')
            blocks.append((kind, text, location or {}))

    try:
        if kind == 'text':
            text = path.read_text(encoding='utf-8-sig')
            if suffix in ('.md', '.markdown'):
                for part in re.split(r'\n\s*\n', text):
                    lines = part.splitlines()
                    add('heading' if lines and lines[0].startswith('#') else 'paragraph', part)
            elif suffix in TEXT - {'.txt', '.log', '.md', '.markdown'}:
                lines = text.splitlines()
                for i in range(0, len(lines), 40):
                    add('code', '\n'.join(lines[i:i + 40]), {'line_start': i + 1, 'line_end': min(i + 40, len(lines))})
            else:
                for part in re.split(r'\n\s*\n', text):
                    add('paragraph', part)
        elif kind == 'table':
            with path.open(newline='', encoding='utf-8-sig') as stream:
                rows = csv.reader(stream, delimiter='\t' if suffix == '.tsv' else ',')
                headers = next(rows, [])
                if len(headers) > 256:
                    raise ValueError('too many table columns')
                for row_no, row in enumerate(rows, 2):
                    if row_no > MAX_ELEMENTS + 1 or len(row) > 256:
                        raise ValueError('table row/column limit exceeded')
                    add('table_row', ' | '.join(f'{h or "column " + str(i)}: {v}' for i, (h, v) in enumerate(zip(headers, row), 1)), {'row': row_no})
                    if len(row) > len(headers):
                        warnings.append(f'row {row_no}: extra values ignored')
        elif kind == 'jsonl':
            with path.open(encoding='utf-8-sig') as stream:
                for line_no, line in enumerate(stream, 1):
                    if line.strip():
                        add('record', json.dumps(json.loads(line), ensure_ascii=False), {'line_start': line_no, 'line_end': line_no})
        elif kind == 'json':
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            if isinstance(data, list):
                for i, entry in enumerate(data):
                    add('record', json.dumps(entry, ensure_ascii=False), {'item': i})
            elif isinstance(data, dict):
                for key, value in data.items():
                    add('record', f'{key}: {json.dumps(value, ensure_ascii=False)}', {'key': key})
            else:
                add('record', json.dumps(data, ensure_ascii=False))
        elif kind == 'html':
            parser = Blocks()
            parser.feed(path.read_text(encoding='utf-8-sig'))
            parser.flush()
            for kind, text, location in parser.blocks:
                add(kind, text, location)
        elif kind == 'xml':
            with path.open('rb') as stream:
                prefix = stream.read(65536).upper()
                if b'<!DOCTYPE' in prefix or b'<!ENTITY' in prefix:
                    raise ValueError('XML DTD/entities are not allowed')
            for event, node in ElementTree.iterparse(path, events=('end',)):
                if len(node) == 0 and node.text and node.text.strip():
                    add('record', f'{node.tag}: {node.text}', {'tag': node.tag})
                node.clear()
        elif kind == 'pdf':
            import fitz
            with fitz.open(path) as pdf:
                if pdf.needs_pass:
                    raise EncryptedDocumentError(path, 'password-protected PDF')
                if len(pdf) > 2000:
                    raise ValueError('PDF page limit exceeded (2000)')
                for index, page in enumerate(pdf):
                    text = page.get_text(sort=True)
                    if not text.strip():
                        warnings.append(f'page {index + 1}: no extractable text (OCR not enabled)')
                    else:
                        pdf_pages_extracted += 1
                    add('paragraph', text, {'page': index + 1})
        elif kind == 'office':
            checked_zip(path)
            if suffix == '.docx':
                from docx import Document as WordDocument
                from docx.oxml.ns import qn
                doc = WordDocument(path)
                # Document order, including tables (not separate passes).
                for child in doc.element.body.iterchildren():
                    if child.tag == qn('w:p'):
                        from docx.text.paragraph import Paragraph
                        para = Paragraph(child, doc)
                        add('heading' if para.style.name.startswith('Heading') else 'paragraph', para.text, {'section': para.style.name})
                    elif child.tag == qn('w:tbl'):
                        from docx.table import Table
                        table = Table(child, doc)
                        rows = table.rows
                        headers = [cell.text for cell in rows[0].cells] if rows else []
                        for row_no, row in enumerate(rows[1:], 2):
                            add('table_row', ' | '.join(f'{h}: {c.text}' for h, c in zip(headers, row.cells)), {'row': row_no})
            elif suffix == '.xlsx':
                from openpyxl import load_workbook
                from openpyxl.utils import get_column_letter
                wb = load_workbook(path, read_only=True, data_only=True, keep_links=False)
                try:
                    for sheet in wb:
                        rows = sheet.iter_rows(values_only=True)
                        headers = next(rows, ())
                        if len(headers) > 256:
                            raise ValueError('too many columns')
                        for row_no, row in enumerate(rows, 2):
                            if row_no > MAX_ELEMENTS + 1 or len(row) > 256:
                                raise ValueError('table row/column limit exceeded')
                            values = [(str(h) if h is not None else f'column {i}', v) for i, (h, v) in enumerate(zip(headers, row), 1) if v is not None]
                            add('table_row', ' | '.join(f'{h}: {v}' for h, v in values), {'sheet': sheet.title, 'cell_range': f'A{row_no}:{get_column_letter(len(headers))}{row_no}' if headers else f'A{row_no}'})
                finally:
                    wb.close()
            else:
                from pptx import Presentation
                for slide_no, slide in enumerate(Presentation(path).slides, 1):
                    for shape in slide.shapes:
                        if shape.has_text_frame:
                            add('paragraph', shape.text, {'slide': slide_no})
                        if shape.has_table:
                            headers = [cell.text for cell in shape.table.rows[0].cells]
                            for row_no, row in enumerate(shape.table.rows[1:], 2):
                                add('table_row', ' | '.join(f'{h}: {c.text}' for h, c in zip(headers, row.cells)), {'slide': slide_no, 'row': row_no})
    except (UnsupportedDocumentError, EncryptedDocumentError):
        raise
    except Exception as exc:
        raise MalformedDocumentError(path, str(exc)) from exc
    if not blocks:
        raise MalformedDocumentError(path, 'no extractable text')
    elements = [Element(id=f'{digest}:{i}', kind=kind, text=text, location=location) for i, (kind, text, location) in enumerate(blocks)]
    return Document(id=relative_path, source=relative_path, file_hash=digest, elements=elements,
                    metadata={'warnings': warnings, 'pdf_pages_extracted': pdf_pages_extracted})

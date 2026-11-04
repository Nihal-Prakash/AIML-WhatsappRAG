from collections.abc import Iterable

from ingestion.schema import Chunk, Document

import os
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG
from typing import Literal

from ingestion.config import IngestionConfig


RejectReason = Literal[
    "office_lock", "symlink", "not_regular", "empty",
    "too_large", "not_found", "permission_denied", "io_error",
]


@dataclass(frozen=True, slots=True)
class FileValidation:
    path: Path
    accepted: bool
    reason: RejectReason | None = None
    size_bytes: int | None = None
    modified_ns: int | None = None
    detail: str | None = None


def validate_chunk_links(document: Document, chunks: Iterable[Chunk]) -> None:
    element_ids = [element.id for element in document.elements]
    valid_ids = set(element_ids)
    if len(valid_ids) != len(element_ids):
        raise ValueError(f"duplicate element id in document {document.id}")

    seen_chunks: set[str] = set()
    for chunk in chunks:
        if chunk.id in seen_chunks:
            raise ValueError(f"duplicate chunk id: {chunk.id}")
        seen_chunks.add(chunk.id)

        if chunk.document_id != document.id:
            raise ValueError(
                f"chunk {chunk.id} belongs to {chunk.document_id}, expected {document.id}"
            )

        missing = set(chunk.element_ids) - valid_ids
        if missing:
            raise ValueError(
                f"chunk {chunk.id} references unknown elements: {sorted(missing)}"
            )

class FileValidator:
    def __init__(self, config: IngestionConfig) -> None:
        self.config = config

    def validate(self, source: str | Path) -> FileValidation:
        path = Path(source)
        if path.name.startswith(("~$", ".~lock.")):
            return FileValidation(path, False, "office_lock")
        try:
            if not self.config.follow_symlinks and path.is_symlink():
                return FileValidation(path, False, "symlink")
            if not S_ISREG(path.stat().st_mode):
                return FileValidation(path, False, "not_regular")
            flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
            if not self.config.follow_symlinks:
                flags |= getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(path, flags)
            try:
                info = os.fstat(fd)
                if not S_ISREG(info.st_mode):
                    return FileValidation(path, False, "not_regular")
                if info.st_size == 0:
                    return FileValidation(path, False, "empty", 0, info.st_mtime_ns)
                if info.st_size > self.config.max_file_bytes:
                    return FileValidation(path, False, "too_large", info.st_size, info.st_mtime_ns)
                return FileValidation(path, True, size_bytes=info.st_size, modified_ns=info.st_mtime_ns)
            finally:
                os.close(fd)
        except FileNotFoundError:
            return FileValidation(path, False, "not_found")
        except PermissionError as exc:
            return FileValidation(path, False, "permission_denied", detail=str(exc))
        except OSError as exc:
            return FileValidation(path, False, "io_error", detail=str(exc))

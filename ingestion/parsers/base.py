from abc import ABC, abstractmethod
from pathlib import Path

from ingestion.schema import Document


class ParserError(Exception):
    def __init__(self, path: Path, message: str) -> None:
        self.path = path
        self.message = message
        super().__init__(f"{path}: {message}")


class UnsupportedDocumentError(ParserError):
    pass


class MalformedDocumentError(ParserError):
    pass


class EncryptedDocumentError(ParserError):
    pass


class Parser(ABC):
    @abstractmethod
    def parse(self, path: Path, *, document_id: str, file_hash: str) -> Document:
        """Return a source-traceable document or raise ParserError.
        """

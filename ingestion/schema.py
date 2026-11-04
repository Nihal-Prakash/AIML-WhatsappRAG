from dataclasses import dataclass, field
from typing import Any

@dataclass(slots=True)
class Element:
    id: str
    kind: str
    text: str
    location: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.id or not self.kind:
            raise ValueError("provide id and kind")

@dataclass(slots=True)
class Document:
    id: str
    source: str
    file_hash: str
    elements: list[Element] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not all((self.id, self.source, self.file_hash)):
            raise ValueError("document id, source and hash are required")
        if len({element.id for element in self.elements}) != len(self.elements):
            raise ValueError("element ids must be unique within a document")

@dataclass(slots=True)
class Chunk:
    id: str
    document_id: str
    text: str
    token_count: int
    element_ids: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id or not self.document_id or not self.text:
            raise ValueError("chunk id, document id and text are required")
        if self.token_count <= 0 or not self.element_ids:
            raise ValueError("chunk requires tokens and source elements")

from dataclasses import dataclass

@dataclass(frozen=True, slots=True, kw_only=True)
class IngestionConfig:
    max_file_bytes: int = 64 * 1024 * 1024
    max_files: int = 10_000
    max_depth: int = 16
    hash_block_bytes: int = 1024 * 1024
    recursive: bool = True
    include_hidden: bool = False
    follow_symlinks: bool = False

    def __post_init__(self) -> None:
        limits = {
            "max_file_bytes": self.max_file_bytes,
            "max_files": self.max_files,
            "max_depth": self.max_depth,
            "hash_block_bytes": self.hash_block_bytes,
        }
        for name, value in limits.items():
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")
            minimum = 0 if name == "max_depth" else 1
            if value < minimum:
                raise ValueError(f"{name} must be >= {minimum}")

        for name in ("recursive", "include_hidden", "follow_symlinks"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a boolean")

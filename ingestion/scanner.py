import os
from collections.abc import Iterator
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from ingestion.config import IngestionConfig

class FileScanner:
    def __init__(self, config: IngestionConfig) -> None:
        self.config = config

    def scan(self, source: str | Path) -> Iterator[Path]:
        root = Path(source).expanduser().absolute()
        if not root.exists():
            raise FileNotFoundError(root)
        if not self.config.include_hidden and root.name.startswith("."):
            return
        if not self.config.follow_symlinks and root.is_symlink():
            return

        stack: list[tuple[Path, int]] = [(root, 0)]
        seen_dirs: set[tuple[int, int]] = set()
        count = 0
        while stack:
            path, depth = stack.pop()
            info = path.stat()
            if S_ISREG(info.st_mode):
                count += 1
                if count > self.config.max_files:
                    raise ValueError(f"file limit exceeded: {self.config.max_files}")
                yield path
                continue
            if not S_ISDIR(info.st_mode):
                continue
            directory_id = (info.st_dev, info.st_ino)
            if directory_id in seen_dirs:
                continue
            seen_dirs.add(directory_id)
            with os.scandir(path) as listing:
                entries = sorted(listing, key=lambda entry: entry.name)
            for entry in reversed(entries):
                if not self.config.include_hidden and entry.name.startswith("."):
                    continue
                if not self.config.follow_symlinks and entry.is_symlink():
                    continue
                child = Path(entry.path)
                if entry.is_file(follow_symlinks=self.config.follow_symlinks):
                    stack.append((child, depth))
                elif entry.is_dir(follow_symlinks=self.config.follow_symlinks):
                    if self.config.recursive and depth < self.config.max_depth:
                        stack.append((child, depth + 1))

"""Write UTF-8 JSON atomically; refuse to overwrite unless explicitly allowed."""
import json
import os
import tempfile
from pathlib import Path


class JSONExporter:
    def write(self, payload: dict, path: str | Path, *, overwrite: bool = False) -> Path:
        target = Path(path).expanduser().resolve()
        text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        target.parent.mkdir(parents=True, exist_ok=True)
        # Temporary file in the same directory: atomic publication on this filesystem.
        fd, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        temp = Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                file.write(text)
                file.flush()
                os.fsync(file.fileno())
            if overwrite:
                os.replace(temp, target)
            else:
                # Unlike a check followed by replace, link cannot clobber a file
                # that another process creates between the check and publication.
                os.link(temp, target)
        finally:
            temp.unlink(missing_ok=True)
        return target

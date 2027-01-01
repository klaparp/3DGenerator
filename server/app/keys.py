"""Keys for the cloud services. One saved from the web UI (file, mode 600) wins over the one in the env file.

A key can be replaced or removed through the API but never read back: only its last four characters are shown.
"""

import os
from pathlib import Path


class KeyStore:
    def __init__(self, folder: Path, env_key: str = "", name: str = "openrouter"):
        folder.mkdir(parents=True, exist_ok=True)
        self._path, self._env = folder / f"{name}.key", env_key
        self._saved = self._path.read_text().strip() if self._path.is_file() else ""

    def __repr__(self) -> str:
        return f"KeyStore({self.source})"

    @property
    def value(self) -> str:
        return self._saved or self._env

    @property
    def source(self) -> str | None:
        return "gui" if self._saved else "env" if self._env else None

    @property
    def hint(self) -> str | None:
        return f"…{self.value[-4:]}" if self.value else None

    def save(self, key: str) -> None:
        tmp = self._path.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(key)
        tmp.replace(self._path)
        self._saved = key

    def clear(self) -> None:
        self._path.unlink(missing_ok=True)
        self._saved = ""

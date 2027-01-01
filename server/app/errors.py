"""One error type. `code` is translated by the web UI; `detail` is short extra text without secrets."""


class AppError(Exception):
    def __init__(self, code: str, detail: str = "", status: int = 400):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code, self.detail, self.status = code, detail[:300], status

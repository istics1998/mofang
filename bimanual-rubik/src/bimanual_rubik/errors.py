"""The package's error: a failure with a stable code (e.g. "invalid_move") and a message."""

from __future__ import annotations


class RuntimeFault(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)

    def as_dict(self):
        return {"code": self.code, "message": str(self)}

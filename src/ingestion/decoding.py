"""Strict decoding of uploaded files.

``bytes.decode(..., errors="replace")`` silently turns undecodable bytes into
U+FFFD, which would corrupt clinical text before it reaches a Langflow flow.
Reject such uploads instead.
"""
from __future__ import annotations


class UploadDecodeError(ValueError):
    """Uploaded bytes are not valid UTF-8 text."""


def decode_upload_text(content: bytes, filename: str = "upload") -> str:
    """Decode UTF-8 (BOM tolerated, like the parser); raise on invalid bytes."""
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UploadDecodeError(
            f"{filename} is not valid UTF-8 (invalid byte at position {exc.start})"
        ) from exc

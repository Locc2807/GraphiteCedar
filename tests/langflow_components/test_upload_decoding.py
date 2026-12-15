"""Uploads sent to the Langflow ingest flow must decode strictly."""
from __future__ import annotations

import pytest

from ingestion.decoding import UploadDecodeError, decode_upload_text


def test_valid_utf8_roundtrips():
    assert decode_upload_text("Viêm gan B".encode("utf-8")) == "Viêm gan B"


def test_bom_is_stripped():
    assert decode_upload_text(b"\xef\xbb\xbf{}") == "{}"


def test_invalid_bytes_are_rejected_not_replaced():
    with pytest.raises(UploadDecodeError) as exc:
        decode_upload_text(b'{"a": "\xff\xfe"}', "x.json")
    assert "x.json" in str(exc.value)

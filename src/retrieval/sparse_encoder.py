"""Lazy, thread-safe BGE-M3 sparse (lexical) encoder.

One implementation shared by query-time hybrid search (Langflow) and the
``ingestion.sparse_enrich`` CLI, so both use the same model, device and length
limit.

Why this is a separate, optional piece:

* BGE-M3 pulls in torch and a ~2 GB model, so ``flagembedding`` is an optional
  extra (``pip install ".[sparse]"``), not a base dependency.
* When it is missing, or the model cannot be loaded, :class:`SparseEncoderUnavailable`
  is raised and callers fall back to dense-only search instead of crashing.
* Loading happens once, under a lock, so concurrent first requests do not each
  load their own copy of the model.

Configuration (environment):
  ``SPARSE_EMBEDDING_MODEL`` (default ``BAAI/bge-m3``), ``EMBEDDING_DEVICE``
  (``cpu`` or ``cuda[:N]``, default ``cpu``), ``EMBEDDING_USE_FP16`` (honoured
  only on CUDA; fp16 is slow/unsupported on CPU), ``EMBEDDING_MAX_LENGTH``
  (tokens, default 512).
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-m3"
DEFAULT_MAX_LENGTH = 512


class SparseEncoderUnavailable(RuntimeError):
    """FlagEmbedding is not installed or the BGE-M3 model could not be loaded."""


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


class SparseEncoder:
    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        use_fp16: bool | None = None,
        max_length: int | None = None,
    ):
        self.model_name = model_name or os.getenv("SPARSE_EMBEDDING_MODEL", DEFAULT_MODEL)
        self.device = (device or os.getenv("EMBEDDING_DEVICE", "cpu")).strip()
        requested_fp16 = _env_bool("EMBEDDING_USE_FP16", True) if use_fp16 is None else use_fp16
        # fp16 only helps on GPU; on CPU it is slow or unsupported.
        self.use_fp16 = bool(requested_fp16) and self.device.startswith("cuda")
        self.max_length = int(
            max_length or os.getenv("EMBEDDING_MAX_LENGTH", str(DEFAULT_MAX_LENGTH))
        )
        self._model: Any = None
        self._failure: str | None = None
        self._load_lock = threading.Lock()
        self._encode_lock = threading.Lock()

    # ------------------------------------------------------------------ #

    def load(self) -> Any:
        """Load the model now (idempotent); raises :class:`SparseEncoderUnavailable`."""
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            if self._failure is not None:
                raise SparseEncoderUnavailable(self._failure)
            try:
                from FlagEmbedding import BGEM3FlagModel

                logger.info(
                    "Loading %s for sparse encoding (device=%s, fp16=%s)...",
                    self.model_name, self.device, self.use_fp16,
                )
                try:
                    # FlagEmbedding >= 1.3 takes ``devices``; older releases ``device``.
                    model = BGEM3FlagModel(
                        self.model_name, use_fp16=self.use_fp16, devices=self.device
                    )
                except TypeError:
                    model = BGEM3FlagModel(
                        self.model_name, use_fp16=self.use_fp16, device=self.device
                    )
            except Exception as exc:  # ImportError, download or load failure
                self._failure = f"{type(exc).__name__}: {exc}"
                raise SparseEncoderUnavailable(self._failure) from exc
            self._model = model
            return model

    def encode(self, texts: list[str], batch_size: int = 32) -> list[dict[int, float]]:
        """Return the lexical weights ``{token_id: weight}`` for every text."""
        if not texts:
            return []
        model = self.load()
        # One encode at a time: concurrent calls only oversubscribe CPU/GPU memory.
        with self._encode_lock:
            output = model.encode(
                texts,
                batch_size=batch_size,
                max_length=self.max_length,
                return_dense=False,
                return_sparse=True,
            )
        return [
            {int(token): float(weight) for token, weight in weights.items()}
            for weights in output["lexical_weights"]
        ]

    def encode_one(self, text: str) -> dict[int, float]:
        return self.encode([text])[0]


_shared: SparseEncoder | None = None
_shared_lock = threading.Lock()


def get_sparse_encoder() -> SparseEncoder:
    """Process-wide encoder (model is loaded lazily on first use)."""
    global _shared
    if _shared is None:
        with _shared_lock:
            if _shared is None:
                _shared = SparseEncoder()
    return _shared


def reset_sparse_encoder() -> None:
    """Forget the shared encoder (tests, or after changing the environment)."""
    global _shared
    with _shared_lock:
        _shared = None

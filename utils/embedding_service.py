"""Local embedding generation via Sentence Transformers with offline fallback."""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol, Sequence

import numpy as np

from config import EMBEDDING_MODEL_NAME


class EmbeddingProvider(Protocol):
    """Protocol satisfied by local SentenceTransformer and deterministic test embedders."""

    @property
    def dimension(self) -> int:
        ...

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        ...

    def embed_query(self, query: str) -> np.ndarray:
        ...


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str):
    import requests
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        probe = requests.head(
            f"https://huggingface.co/{model_name}/resolve/main/config.json",
            timeout=3,
            allow_redirects=True,
        )
        if probe.status_code >= 400:
            raise ConnectionError(
                f"HuggingFace Hub unavailable (HTTP {probe.status_code})"
            )
        return SentenceTransformer(model_name)


class _OfflineNgramEmbedder:
    """384-dim local L2-normalized n-gram embedder used only if HF weights are unavailable."""

    def __init__(self, dim: int = 384) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self._dim = dim
        self._vectorizer = HashingVectorizer(
            n_features=dim,
            ngram_range=(1, 2),
            stop_words="english",
            alternate_sign=False,
            norm="l2",
            lowercase=True,
        )

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        mat = self._vectorizer.transform(list(texts)).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return mat / norms


class LocalEmbeddingService:
    """Wrapper around local SentenceTransformer with graceful offline fallback."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        allow_offline_fallback: bool = True,
    ) -> None:
        self.model_name = model_name
        self.allow_offline_fallback = allow_offline_fallback
        self._model = None
        self._fallback_model: _OfflineNgramEmbedder | None = None
        self.is_transformer_active: bool = False
        self.backend_label: str = model_name
        self.load_error: str | None = None

    def _ensure_backend(self) -> None:
        if self._model is not None or self._fallback_model is not None:
            return
        try:
            self._model = _load_sentence_transformer(self.model_name)
            self.is_transformer_active = True
            self.backend_label = self.model_name
        except Exception as exc:
            self.load_error = str(exc)
            if not self.allow_offline_fallback:
                raise
            self._fallback_model = _OfflineNgramEmbedder(dim=384)
            self.is_transformer_active = False
            self.backend_label = "offline-ngram-384 (SentenceTransformer uncached)"

    @property
    def dimension(self) -> int:
        self._ensure_backend()
        if self._model is not None:
            dim = self._model.get_sentence_embedding_dimension()
            return int(dim) if dim else 384
        return 384

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a sequence of passages into L2-normalized float32 embeddings."""
        text_list = [str(t) for t in texts]
        if not text_list:
            return np.zeros((0, self.dimension), dtype=np.float32)

        self._ensure_backend()
        if self._model is not None:
            vectors = self._model.encode(
                text_list,
                batch_size=32,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.asarray(vectors, dtype=np.float32)

        assert self._fallback_model is not None
        return self._fallback_model.encode(text_list)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into shape (1, dim) float32 normalized array."""
        return self.embed_texts([query])

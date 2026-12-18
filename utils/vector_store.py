"""Patient-isolated FAISS vector store backed by MediTrack SQLite metadata."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from config import FAISS_INDEX_DIR
from database import (
    DEFAULT_DB_PATH,
    fetch_chunks_by_vector_ids,
    get_max_vector_id,
    save_document_chunks,
)


@dataclass
class RetrievedChunk:
    """Chunk retrieved from vector search with similarity score and source provenance."""

    chunk_id: str
    vector_id: int
    document_id: int
    patient_id: int
    filename: str
    page_number: int
    section_title: str
    chunk_index: int
    chunk_text: str
    similarity_score: float


def _patient_index_filename(patient_id: int) -> str:
    """Create a filesystem-safe, collision-free index filename per integer patient_id."""
    pid_str = str(int(patient_id))
    digest = hashlib.sha256(f"patient:{pid_str}".encode("utf-8")).hexdigest()[:16]
    return f"patient_{pid_str}_{digest}.faiss"


class PatientVectorStore:
    """Per-patient FAISS IndexIDMap2(IndexFlatIP) synchronized with SQLite metadata."""

    def __init__(
        self,
        *,
        db_path: Path | str = DEFAULT_DB_PATH,
        index_dir: Path | str = FAISS_INDEX_DIR,
    ) -> None:
        self.db_path = db_path
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def _index_path(self, patient_id: int) -> Path:
        return self.index_dir / _patient_index_filename(patient_id)

    def _load_or_create_index(self, patient_id: int, dimension: int) -> faiss.IndexIDMap2:
        path = self._index_path(patient_id)
        if path.exists():
            index = faiss.read_index(str(path))
            if index.d != dimension:
                raise ValueError(
                    f"Embedding dimension mismatch for patient '{patient_id}': "
                    f"index has {index.d}, expected {dimension}"
                )
            return index
        base_index = faiss.IndexFlatIP(dimension)
        return faiss.IndexIDMap2(base_index)

    def add_chunks(
        self,
        patient_id: int,
        chunks: list[dict[str, Any]],
        embeddings: np.ndarray,
    ) -> list[int]:
        """Store embeddings in the patient's isolated FAISS index and save metadata in SQLite."""
        if not chunks:
            return []

        target_pid = int(patient_id)
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("Embeddings shape must be (len(chunks), dim)")

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        vectors = vectors / norms

        next_id = get_max_vector_id(db_path=self.db_path) + 1
        vector_ids = list(range(next_id, next_id + len(chunks)))

        enriched_chunks: list[dict[str, Any]] = []
        for idx, chunk in enumerate(chunks):
            if int(chunk["patient_id"]) != target_pid:
                raise ValueError(
                    f"Patient isolation violation: chunk patient_id '{chunk['patient_id']}' "
                    f"does not match target '{target_pid}'"
                )
            enriched = dict(chunk)
            enriched["vector_id"] = vector_ids[idx]
            enriched_chunks.append(enriched)

        index = self._load_or_create_index(target_pid, vectors.shape[1])
        ids_array = np.asarray(vector_ids, dtype=np.int64)
        index.add_with_ids(vectors, ids_array)

        save_document_chunks(enriched_chunks, db_path=self.db_path)
        faiss.write_index(index, str(self._index_path(target_pid)))
        return vector_ids

    def search(
        self,
        patient_id: int,
        query_embedding: np.ndarray,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Search ONLY the target patient's FAISS index and verify patient_id in SQLite."""
        target_pid = int(patient_id)
        path = self._index_path(target_pid)
        if not path.exists():
            return []

        index = faiss.read_index(str(path))
        if index.ntotal == 0:
            return []

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        if q_vec.ndim == 1:
            q_vec = q_vec.reshape(1, -1)
        q_norm = np.linalg.norm(q_vec, axis=1, keepdims=True)
        q_norm = np.where(q_norm == 0, 1.0, q_norm)
        q_vec = q_vec / q_norm

        k = min(max(1, top_k), int(index.ntotal))
        scores, ids = index.search(q_vec, k)

        matched_ids = [int(vid) for vid in ids[0] if vid >= 0]
        if not matched_ids:
            return []

        meta_by_vid = fetch_chunks_by_vector_ids(
            matched_ids,
            patient_id=target_pid,
            db_path=self.db_path,
        )

        results: list[RetrievedChunk] = []
        for score, vid in zip(scores[0], ids[0]):
            if vid < 0:
                continue
            vid_int = int(vid)
            meta = meta_by_vid.get(vid_int)
            if not meta or int(meta["patient_id"]) != target_pid:
                continue
            sim = float(score)
            if sim < min_score:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=str(meta["chunk_id"]),
                    vector_id=vid_int,
                    document_id=int(meta["document_id"]),
                    patient_id=int(meta["patient_id"]),
                    filename=str(meta["filename"]),
                    page_number=int(meta["page_number"]),
                    section_title=str(meta.get("section_title") or "General"),
                    chunk_index=int(meta["chunk_index"]),
                    chunk_text=str(meta["chunk_text"]),
                    similarity_score=sim,
                )
            )
        return results

    def count_patient_vectors(self, patient_id: int) -> int:
        """Return number of indexed chunks for a specific patient."""
        path = self._index_path(int(patient_id))
        if not path.exists():
            return 0
        index = faiss.read_index(str(path))
        return int(index.ntotal)

    def remove_vectors(self, patient_id: int, vector_ids: list[int] | tuple[int, ...]) -> int:
        """Remove specific vector IDs from the target patient's FAISS index."""
        if not vector_ids:
            return 0
        target_pid = int(patient_id)
        path = self._index_path(target_pid)
        if not path.exists():
            return 0

        index = faiss.read_index(str(path))
        ids_array = np.asarray([int(v) for v in vector_ids], dtype=np.int64)
        removed = int(index.remove_ids(ids_array))
        faiss.write_index(index, str(path))
        return removed

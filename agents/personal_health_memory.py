"""Agent 4: Personal Health Memory (Patient-Isolated Local RAG over Medical Documents)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
import time
from typing import Any
import uuid

from config import (
    CHUNK_OVERLAP_CHARS,
    CHUNK_SIZE_CHARS,
    DEFAULT_TOP_K,
    FAISS_INDEX_DIR,
    HEALTH_MEMORY_UPLOADS_DIR,
    MIN_SIMILARITY_THRESHOLD,
    MediTrackConfig,
    load_config,
)
from database import (
    DEFAULT_DB_PATH,
    delete_medical_document,
    fetch_document_chunks,
    fetch_medical_document_by_hash,
    fetch_medical_documents,
    get_connection,
    insert_medical_document,
    record_agent_activity,
    save_chat_turn,
)
from ollama_client import OllamaClient, OllamaError
from utils.document_chunker import chunk_extracted_document
from utils.document_extractor import compute_file_hash, extract_document
from utils.embedding_service import EmbeddingProvider, LocalEmbeddingService
from utils.ocr_processor import LocalOCRProcessor
from utils.vector_store import PatientVectorStore, RetrievedChunk

AGENT_ID = "agent_4"
AGENT_NAME = "Personal Health Memory"

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

SAFETY_SYSTEM_PROMPT = """You are MediTrack's Personal Health Memory Assistant.
Your role is strictly to help a patient retrieve and understand facts already recorded in THEIR OWN uploaded medical documents.

CRITICAL SAFETY RULES:
1. Ground every single statement strictly in the <retrieved_documents> context below. Never use outside medical assumptions or invent missing facts, dates, dosages, or test results.
2. Do NOT diagnose medical conditions or diseases.
3. Do NOT prescribe medications or recommend changing, starting, or stopping any medication or treatment.
4. Do NOT make independent clinical decisions.
5. If the requested information is not explicitly present in the retrieved excerpts, clearly reply: "I could not find this information in your uploaded medical documents."
6. Cite your sources inline for every fact using the format [Document: <filename>, Page <page_number>, Section: <section_title>].
7. Keep your tone clear, concise, factual, and patient-friendly."""

SUMMARY_INTENT_RE = re.compile(
    r"\b(summari[sz]e|summary|overview|all\s+(?:my\s+)?documents|everything\s+uploaded)\b",
    re.IGNORECASE,
)


@dataclass
class Citation:
    """Structured source reference returned alongside RAG answers."""

    document_id: int
    filename: str
    page_number: int
    section_title: str
    similarity_score: float
    excerpt: str


@dataclass
class IngestionResult:
    """Outcome summary returned after ingesting a patient document."""

    document_id: int
    patient_id: int
    filename: str
    doc_type: str
    page_count: int
    chunks_indexed: int
    extraction_method: str
    deduplicated: bool = False


@dataclass
class MemoryAnswer:
    """Grounded response returned by PersonalHealthMemoryAgent.ask()."""

    patient_id: int
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    grounded: bool = True
    used_llm: bool = True
    model_name: str = ""
    disclaimer: str = (
        "Informational recall from your uploaded records only — not medical advice, "
        "diagnosis, or a substitute for consulting your healthcare provider."
    )


def _strip_thinking_tags(text: str) -> str:
    cleaned = _THINK_TAG_RE.sub("", text or "")
    if "</think>" in cleaned and "<think>" not in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    return cleaned.strip()


class PersonalHealthMemoryAgent:
    """Organizes, embeds, indexes, and answers questions over patient-specific medical records."""

    AGENT_ID = AGENT_ID
    AGENT_NAME = AGENT_NAME

    def __init__(
        self,
        *,
        db_path: Path | str = DEFAULT_DB_PATH,
        config: MediTrackConfig | None = None,
        vector_store: PatientVectorStore | None = None,
        embedding_service: EmbeddingProvider | None = None,
        client: OllamaClient | None = None,
        ocr_processor: LocalOCRProcessor | None = None,
        uploads_dir: Path | str = HEALTH_MEMORY_UPLOADS_DIR,
        vector_dir: Path | str = FAISS_INDEX_DIR,
        min_similarity: float = MIN_SIMILARITY_THRESHOLD,
    ) -> None:
        self.db_path = db_path
        self.config = config if config is not None else load_config()
        self.vector_store = (
            vector_store
            if vector_store is not None
            else PatientVectorStore(db_path=self.db_path, index_dir=vector_dir)
        )
        self.embedding_service: EmbeddingProvider = (
            embedding_service
            if embedding_service is not None
            else LocalEmbeddingService()
        )
        if client is not None:
            self.client = client
        else:
            self.client = OllamaClient.from_config(
                self.config,
                agent_name=AGENT_ID,
                use_backup=False,
                allow_backup_fallback=False,
            )
            if self.client.timeout < 180.0:
                self.client.timeout = 180.0
        self.ocr_processor = (
            ocr_processor if ocr_processor is not None else LocalOCRProcessor()
        )
        self.uploads_dir = Path(uploads_dir)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.min_similarity = min_similarity

    def _get_patient(self, patient_id: int) -> dict[str, Any]:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM patients WHERE id = ?",
                (int(patient_id),),
            ).fetchone()
        if row is None:
            raise ValueError(f"Unknown patient_id: {patient_id}")
        return dict(row)

    @staticmethod
    def _doc_filename(doc: dict[str, Any]) -> str:
        file_ref = str(doc.get("file_ref") or "").strip()
        if file_ref:
            return Path(file_ref).name
        return str(doc.get("title") or f"document_{doc.get('id')}")

    def ingest_uploaded_bytes(
        self,
        patient_id: int,
        filename: str,
        raw_bytes: bytes,
        doc_type: str = "Medical Record",
        *,
        source_provider: str = "Patient Upload",
    ) -> IngestionResult:
        """Persist original uploaded bytes under a patient-scoped folder and index them."""
        self._get_patient(patient_id)
        if not raw_bytes:
            raise ValueError(f"Uploaded file '{filename}' is empty.")

        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name).strip("_") or "record"
        patient_dir = self.uploads_dir / f"patient_{int(patient_id)}"
        patient_dir.mkdir(parents=True, exist_ok=True)
        dest_path = patient_dir / safe_name
        if dest_path.exists():
            dest_path = patient_dir / f"{dest_path.stem}_{uuid.uuid4().hex[:6]}{dest_path.suffix}"
        dest_path.write_bytes(raw_bytes)
        return self.ingest_document(
            patient_id=patient_id,
            file_path=dest_path,
            doc_type=doc_type,
            source_provider=source_provider,
            display_filename=Path(filename).name,
        )

    def ingest_document(
        self,
        patient_id: int,
        file_path: Path | str,
        doc_type: str = "Medical Record",
        *,
        source_provider: str = "Patient Upload",
        display_filename: str | None = None,
        chunk_size: int = CHUNK_SIZE_CHARS,
        chunk_overlap: int = CHUNK_OVERLAP_CHARS,
    ) -> IngestionResult:
        """Extract text, chunk with page/section tags, embed locally, and store in FAISS + SQLite."""
        self._get_patient(patient_id)
        target_pid = int(patient_id)
        path = Path(file_path)
        file_hash = compute_file_hash(path)
        shown_name = display_filename or path.name

        existing = fetch_medical_document_by_hash(
            patient_id=target_pid,
            file_hash=file_hash,
            db_path=self.db_path,
        )
        if existing is not None:
            existing_chunks = fetch_document_chunks(
                target_pid,
                document_id=int(existing["id"]),
                db_path=self.db_path,
            )
            if existing_chunks:
                return IngestionResult(
                    document_id=int(existing["id"]),
                    patient_id=target_pid,
                    filename=self._doc_filename(existing),
                    doc_type=str(existing["document_type"]),
                    page_count=int(existing.get("page_count") or 1),
                    chunks_indexed=len(existing_chunks),
                    extraction_method=str(existing.get("extraction_method") or "cached"),
                    deduplicated=True,
                )

        started = time.perf_counter()
        extracted = extract_document(path, ocr_processor=self.ocr_processor)
        chunks = chunk_extracted_document(
            extracted,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise ValueError(
                f"No readable text could be extracted from '{shown_name}'."
            )

        summary_preview = extracted.full_text[:600].strip()
        if existing is None:
            doc_id = insert_medical_document(
                patient_id=target_pid,
                title=shown_name,
                document_type=doc_type,
                source_provider=source_provider,
                summary=summary_preview,
                extracted_tags=f"health_memory,{doc_type.lower().replace(' ', '_')}",
                file_ref=str(path),
                file_hash=extracted.file_hash,
                page_count=extracted.page_count,
                extracted_text=extracted.full_text,
                extraction_method=extracted.extraction_method,
                status="indexed",
                db_path=self.db_path,
            )
        else:
            doc_id = int(existing["id"])

        texts = [c.chunk_text for c in chunks]
        embeddings = self.embedding_service.embed_texts(texts)

        chunk_records = [
            {
                "chunk_id": f"DOC{doc_id}-C{c.chunk_index:04d}",
                "document_id": doc_id,
                "patient_id": target_pid,
                "filename": shown_name,
                "page_number": c.page_number,
                "section_title": c.section_title,
                "chunk_index": c.chunk_index,
                "chunk_text": c.chunk_text,
            }
            for c in chunks
        ]
        self.vector_store.add_chunks(
            patient_id=target_pid,
            chunks=chunk_records,
            embeddings=embeddings,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)

        record_agent_activity(
            patient_id=target_pid,
            agent_id=self.AGENT_ID,
            agent_name=self.AGENT_NAME,
            model_name=self.client.model,
            action="Ingest medical document",
            summary=(
                f"Indexed '{shown_name}' ({extracted.page_count} page(s), "
                f"{len(chunk_records)} chunk(s) via {extracted.extraction_method})."
            ),
            status="completed",
            latency_ms=latency_ms,
            structured_payload={
                "document_id": doc_id,
                "filename": shown_name,
                "page_count": extracted.page_count,
                "chunks_indexed": len(chunk_records),
                "extraction_method": extracted.extraction_method,
                "embedding_backend": getattr(
                    self.embedding_service, "backend_label", "custom"
                ),
            },
            db_path=self.db_path,
        )

        return IngestionResult(
            document_id=doc_id,
            patient_id=target_pid,
            filename=shown_name,
            doc_type=doc_type,
            page_count=extracted.page_count,
            chunks_indexed=len(chunk_records),
            extraction_method=extracted.extraction_method,
            deduplicated=False,
        )

    def retrieve_context(
        self,
        patient_id: int,
        question: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks strictly isolated to patient_id."""
        target_pid = int(patient_id)
        patient_docs = fetch_medical_documents(target_pid, db_path=self.db_path)
        if not patient_docs:
            return []

        is_summary = bool(SUMMARY_INTENT_RE.search(question))
        is_dense = getattr(self.embedding_service, "is_transformer_active", True)
        base_threshold = self.min_similarity if is_dense else min(self.min_similarity, 0.10)
        effective_min_score = 0.05 if is_summary else base_threshold

        query_vec = self.embedding_service.embed_query(question)
        retrieved = self.vector_store.search(
            patient_id=target_pid,
            query_embedding=query_vec,
            top_k=max(top_k, len(patient_docs) * 2) if is_summary else top_k,
            min_score=effective_min_score,
        )

        if is_summary:
            seen_docs = {c.document_id for c in retrieved}
            for doc in patient_docs:
                doc_id = int(doc["id"])
                if doc_id not in seen_docs:
                    doc_chunks = fetch_document_chunks(
                        target_pid,
                        document_id=doc_id,
                        db_path=self.db_path,
                    )
                    if doc_chunks:
                        first = doc_chunks[0]
                        retrieved.append(
                            RetrievedChunk(
                                chunk_id=str(first["chunk_id"]),
                                vector_id=int(first["vector_id"]),
                                document_id=int(first["document_id"]),
                                patient_id=target_pid,
                                filename=str(first["filename"]),
                                page_number=int(first["page_number"]),
                                section_title=str(first.get("section_title") or "General"),
                                chunk_index=int(first["chunk_index"]),
                                chunk_text=str(first["chunk_text"]),
                                similarity_score=0.50,
                            )
                        )
        return retrieved

    @staticmethod
    def _build_context_block(chunks: list[RetrievedChunk]) -> str:
        sections: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            sections.append(
                f"[Source {idx} | Document: {chunk.filename} | "
                f"Page {chunk.page_number} | Section: {chunk.section_title} | "
                f"Score: {chunk.similarity_score:.3f}]\n{chunk.chunk_text}"
            )
        return "\n\n---\n\n".join(sections)

    @staticmethod
    def _to_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
        citations: list[Citation] = []
        seen_keys: set[tuple[int, int, str]] = set()
        for chunk in chunks:
            key = (chunk.document_id, chunk.page_number, chunk.chunk_text[:80])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            excerpt = chunk.chunk_text.strip()
            if len(excerpt) > 280:
                excerpt = excerpt[:277].rstrip() + "..."
            citations.append(
                Citation(
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    section_title=chunk.section_title,
                    similarity_score=round(float(chunk.similarity_score), 4),
                    excerpt=excerpt,
                )
            )
        return citations

    @staticmethod
    def _build_extractive_fallback(
        chunks: list[RetrievedChunk], error_reason: str | None = None
    ) -> str:
        """Deterministic grounded response when local Ollama service is unavailable."""
        _ = error_reason
        lines = [
            "> **Offline Excerpt Mode:** Local Ollama (`qwen3:4b`) is not running right now, "
            "so here are the closest matching passages from your uploaded documents.\n"
        ]
        for chunk in chunks[:3]:
            snippet = chunk.chunk_text.strip().replace("\n", " ")
            if len(snippet) > 850:
                snippet = snippet[:847] + "..."
            lines.append(
                f"- **[Document: {chunk.filename}, Page {chunk.page_number}, "
                f"Section: {chunk.section_title}]**: {snippet}"
            )
        return "\n".join(lines)

    def delete_document(self, patient_id: int, document_id: int) -> dict[str, Any] | None:
        """Delete a patient's document from SQLite, FAISS vector store, and local uploads."""
        target_pid = int(patient_id)
        self._get_patient(target_pid)
        deleted = delete_medical_document(
            patient_id=target_pid,
            document_id=int(document_id),
            db_path=self.db_path,
        )
        if deleted is None:
            return None

        vector_ids = deleted.get("deleted_vector_ids") or []
        removed_vectors = self.vector_store.remove_vectors(target_pid, vector_ids)

        doc = deleted["document"]
        file_ref = str(doc.get("file_ref") or "").strip()
        removed_file = False
        if file_ref:
            candidate = Path(file_ref)
            if candidate.is_file():
                try:
                    uploads_root = self.uploads_dir.resolve()
                    rx_root = (self.uploads_dir.parent / "prescriptions").resolve()
                    resolved = candidate.resolve()
                    if resolved.is_relative_to(uploads_root) or resolved.is_relative_to(rx_root):
                        resolved.unlink(missing_ok=True)
                        removed_file = True
                except OSError:
                    removed_file = False

        record_agent_activity(
            patient_id=target_pid,
            agent_id=self.AGENT_ID,
            agent_name=self.AGENT_NAME,
            model_name=self.client.model,
            action="Delete medical document",
            summary=(
                f"Removed '{doc.get('title')}' (doc #{document_id}, "
                f"{removed_vectors} vector(s) cleared)."
            ),
            status="completed",
            structured_payload={
                "document_id": int(document_id),
                "removed_vectors": removed_vectors,
                "removed_file": removed_file,
            },
            db_path=self.db_path,
        )
        return {
            "document_id": int(document_id),
            "title": str(doc.get("title") or ""),
            "removed_vectors": removed_vectors,
            "removed_file": removed_file,
        }

    def ask(
        self,
        patient_id: int,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        save_history: bool = True,
    ) -> MemoryAnswer:
        """Answer a patient's question strictly from their isolated document chunks."""
        clean_question = (question or "").strip()
        if not clean_question:
            raise ValueError("Question cannot be empty.")

        target_pid = int(patient_id)
        patient = self._get_patient(target_pid)
        started = time.perf_counter()

        patient_chunks = fetch_document_chunks(target_pid, db_path=self.db_path)
        if not patient_chunks:
            answer_text = (
                "You do not have any vector-indexed medical documents in Personal Health Memory yet. "
                "Please upload a PDF, DOCX, image, or text record first so I can search it for you."
            )
            result = MemoryAnswer(
                patient_id=target_pid,
                question=clean_question,
                answer=answer_text,
                citations=[],
                grounded=True,
                used_llm=False,
                model_name=self.client.model,
            )
            if save_history:
                save_chat_turn(
                    patient_id=target_pid,
                    agent_id=self.AGENT_ID,
                    agent_name=self.AGENT_NAME,
                    question=clean_question,
                    answer=answer_text,
                    citations=[],
                    db_path=self.db_path,
                )
            return result

        retrieved = self.retrieve_context(
            patient_id=target_pid,
            question=clean_question,
            top_k=top_k,
        )
        if not retrieved:
            patient_docs = fetch_medical_documents(target_pid, db_path=self.db_path)
            doc_names = ", ".join(self._doc_filename(d) for d in patient_docs)
            answer_text = (
                "I could not find relevant information for that question in your uploaded "
                f"medical documents ({doc_names}). Please check whether the document "
                "containing those details has been uploaded."
            )
            result = MemoryAnswer(
                patient_id=target_pid,
                question=clean_question,
                answer=answer_text,
                citations=[],
                grounded=True,
                used_llm=False,
                model_name=self.client.model,
            )
            if save_history:
                save_chat_turn(
                    patient_id=target_pid,
                    agent_id=self.AGENT_ID,
                    agent_name=self.AGENT_NAME,
                    question=clean_question,
                    answer=answer_text,
                    citations=[],
                    db_path=self.db_path,
                )
            return result

        context_block = self._build_context_block(retrieved)
        citations = self._to_citations(retrieved)

        user_prompt = (
            f"Patient Name: {patient['full_name']}\n"
            f"Patient Question: {clean_question}\n\n"
            f"<retrieved_documents>\n{context_block}\n</retrieved_documents>\n\n"
            "Instructions: Answer the patient's question using ONLY facts from "
            "<retrieved_documents>. Include inline citations like "
            "[Document: filename, Page X, Section: Y]. Do not diagnose or recommend "
            "medication changes. If a requested detail is missing, say so explicitly."
        )
        messages = [
            {"role": "system", "content": SAFETY_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        used_llm = True
        responded_model = self.client.model
        try:
            chat_response = self.client.chat(
                messages,
                options={"temperature": 0.1, "num_predict": 1400},
                think=False,
                use_backup=False,
            )
            responded_model = chat_response.model
            answer_text = _strip_thinking_tags(chat_response.content)
            if not answer_text:
                used_llm = False
                answer_text = self._build_extractive_fallback(
                    retrieved, "empty response from LLM"
                )
        except (OllamaError, Exception) as exc:
            used_llm = False
            answer_text = self._build_extractive_fallback(retrieved, str(exc))

        latency_ms = int((time.perf_counter() - started) * 1000)
        result = MemoryAnswer(
            patient_id=target_pid,
            question=clean_question,
            answer=answer_text,
            citations=citations,
            grounded=True,
            used_llm=used_llm,
            model_name=responded_model,
        )

        if save_history:
            save_chat_turn(
                patient_id=target_pid,
                agent_id=self.AGENT_ID,
                agent_name=self.AGENT_NAME,
                question=clean_question,
                answer=answer_text,
                citations=[asdict(c) for c in citations],
                db_path=self.db_path,
            )

        record_agent_activity(
            patient_id=target_pid,
            agent_id=self.AGENT_ID,
            agent_name=self.AGENT_NAME,
            model_name=responded_model,
            action="Answer health memory query",
            summary=(
                f"Answered query using {'Qwen3:4B RAG' if used_llm else 'extractive fallback'} "
                f"with {len(citations)} citation(s)."
            ),
            status="completed" if used_llm else "warning",
            latency_ms=latency_ms,
            structured_payload={
                "question": clean_question,
                "used_llm": used_llm,
                "citation_count": len(citations),
            },
            db_path=self.db_path,
        )
        return result

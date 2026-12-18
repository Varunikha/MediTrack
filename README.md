# MediTrack

**A local-first, privacy-focused Agentic AI Healthcare Coordination System built with Python, Streamlit, SQLite, FAISS, scikit-learn, and local Qwen3:4B via Ollama.**

MediTrack helps individuals and families organize prescriptions, upcoming clinical appointments, follow-up goals, and medical documents inside isolated per-profile health vaults running entirely on local hardware without paid external APIs.

---

## Problem Statement & Objectives

Managing healthcare information across prescriptions, clinic visits, lab reports, and multiple family members often leads to fragmented records, missed follow-up instructions, and forgotten preparation steps. Cloud AI tools also raise privacy concerns when handling personal medical records.

MediTrack addresses this with four core objectives:
1. **Local Privacy & Multi-Profile Organization:** Keep all family accounts, patient records, uploaded medical files, and vector embeddings locally in SQLite and patient-isolated FAISS indexes.
2. **Human-in-the-Loop Safety:** Require explicit human verification before saving extracted medications or recording reminder approvals, with no autonomous clinical decisions or SMS dispatch.
3. **Structured Extraction & Visit Readiness:** Convert unstructured prescription scans, discharge notes, and lab reports into organized SQLite records, next-appointment booking suggestions, and pre-visit improvement goals.
4. **Grounded Personal Health Recall:** Enable patient-isolated retrieval-augmented generation (RAG) over uploaded health records with exact document and page citations.

---

## Features of the Three AI Agents

MediTrack implements **exactly three AI agents** sharing a unified SQLite database (`meditrack.db`) and local `OllamaClient`:

### 1. Prescription Intelligence (`agents/prescription_agent.py`)
- **Local OCR (`utils/ocr_processor.py`):** Extracts text from uploaded `PDF`, `PNG`, `JPG`, and `JPEG` files (up to 10 MB) using **PyMuPDF** (embedded PDF text + scanned page rendering) and **RapidOCR** (`rapidocr-onnxruntime`), reporting `ocr_confidence` independently from LLM confidence.
- **Structured Extraction (`utils/prescription_parser.py`):** Uses **Qwen3:4B** via Ollama JSON mode plus Python schema validation (`PRESCRIPTION_EXTRACTION_SCHEMA`) to extract medication name, dosage, frequency, route, prescriber, dates, and special instructions. Missing or unclear fields remain `null` and are surfaced in `missing_fields` and `ambiguities`.
- **Safety Checks & Human Approval:** Flags potential allergy conflicts (against `patients.allergies`) and duplicate active prescriptions as non-autonomous review warnings. Users inspect raw OCR text, edit any extracted field, and explicitly **Approve** or **Reject** each medication before saving to SQLite (with duplicate submission prevention and original file archiving).

### 2. Predictive Appointment Guardian (`agents/appointment_guardian.py`)
- **No-Show Risk Prediction:** Uses a pre-trained **Random Forest** classifier (`models/appointment_no_show_model.pkl`, version `rf-noshow-v1.0`) and leak-free preprocessing (`utils/appointment_preprocessing.py`) to estimate missed-appointment probability (`Low`, `Medium`, `High`, or `Unknown`) with feature sensitivity explanations. Legacy visits lacking a recorded booking timestamp (`scheduled_at`) honestly display `"Insufficient booking history"` rather than fabricating features.
- **Document Extraction & Improvement Planning:** Analyzes uploaded discharge summaries, clinic notes, or lab reports (`PDF`, `DOCX`, `PNG`, `JPG`, `JPEG`, `TXT`, `MD`)—or the active profile's stored SQLite tasks/medications—using **Qwen3:4B** (with deterministic offline heuristic fallback) to recommend when to book next (`recommended_date`, `book_by_date`, `booking_urgency`), extract pre-visit improvement/preparation goals, and **auto-fill the Create Appointment booking form**.
- **Human-Approved Reminder Proposals:** Queues reminder suggestions in SQLite `pending_actions` for explicit **Approve** or **Reject** review. **Approving records user authorization in SQLite only—MediTrack does not send SMS messages automatically or claim SMS delivery.**

### 3. Personal Health Memory (`agents/personal_health_memory.py`)
- **Multi-Format Extraction & Chunking (`utils/document_extractor.py`, `utils/document_chunker.py`):** Extracts text with page preservation across `PDF`, `DOCX`, `PNG`, `JPG`, `JPEG`, `TXT`, `MD`, `CSV`, and `JSON`, then splits content into section-aware overlapping chunks (`700` chars, `120` overlap).
- **Local Embeddings & Isolated FAISS Vector Store (`utils/embedding_service.py`, `utils/vector_store.py`):** Generates normalized 384-dimensional embeddings locally using **`sentence-transformers/all-MiniLM-L6-v2`** (falling back cleanly to a deterministic local 384-d n-gram embedder if HuggingFace weights are unavailable offline) and stores vectors in per-patient FAISS files (`patient_{id}_{hash}.faiss`) double-checked by `patient_id` in SQLite.
- **Grounded RAG Q&A & File Lifecycle:** Answers patient questions strictly from their own indexed chunks using **Qwen3:4B** with inline `[Document, Page, Section]` citations (and grounded extractive excerpt fallback when Ollama is offline). Supports uploading new files, filtering RAG-ready documents, and cleanly deleting unneeded documents from SQLite, FAISS (`remove_ids`), and local upload storage.

### Core Application & Family Workspace Features
- **Family Login & Multi-Profile Isolation (`app.py`, `database.py`):** One account login (salted PBKDF2-HMAC-SHA256 password hashing) supports creating, switching, and deleting unlimited family member profiles. All records, notifications, agent logs, and FAISS indexes are strictly isolated per `patient_id`.
- **Home Dashboard & Notifications (`views.py`, `services.py`):** Displays the active family profile, toast & panel notifications from SQLite (overdue/pending follow-up tasks, upcoming appointments, pending reminder approvals, medication reviews), 4 dynamic SQLite KPI cards, quick navigation to all three agents, and an appointments-by-status chart.
- **In-App Ollama Controls:** Live Ollama status indicator and 1-click **Connect Ollama** / endpoint controls in the sidebar and across all three agent pages.
- **Read-Only Database Viewer:** Top-bar **View Database** inspector covering all 10 clinical tables scoped to the active profile with `PRAGMA query_only = ON` protection and optional contact masking.

---

## Architecture & Workflow

```text
+-------------------------------------------------------------------------+
|                       Streamlit Frontend (app.py)                       |
|   Login / Family Profiles | Home & Notifications | Read-Only DB Viewer  |
|   1. Prescription Intelligence | 2. Appointment Guardian | 3. Health Memory |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                  Application Service Layer (services.py)                |
|   Upload validation, profile isolation, notifications, Ollama launcher  |
+-------------------+--------------------------------+--------------------+
                    |                                |
                    v                                v
+------------------------------------+  +---------------------------------+
|      AI Agents & Utilities         |  |   Local Persistence & Runtime   |
|  - agents/prescription_agent.py    |  |  - database.py (SQLite ORM/SQL) |
|  - agents/appointment_guardian.py  |  |  - ollama_client.py (Qwen3:4B)  |
|  - agents/personal_health_memory.py|  |  - models/*.pkl (Random Forest) |
|  - utils/* (OCR, chunker, FAISS)   |  |  - data/vector_store/*.faiss    |
+------------------------------------+  +---------------------------------+
```

Note on agent IDs in code/config: `meditrack_config.json` defines slots `agent_1` (Prescription Intelligence), `agent_3` (Predictive Appointment Guardian), and `agent_4` (Personal Health Memory), all configured to use `qwen3:4b` at `http://localhost:11434/api/chat` (`agent_2` is a reserved configuration slot only—no fourth agent or coordinator is implemented).

---

## Technologies & Dependencies

All dependencies are listed in [`requirements.txt`](requirements.txt):

- **UI & Visualization:** `streamlit>=1.38.0`, `plotly>=5.22.0`, `pandas>=2.2.0`
- **Local LLM Runtime:** **Ollama** (`http://localhost:11434/api/chat`) running `qwen3:4b` (using Python `urllib.request`)
- **OCR & Document Processing:** `pymupdf>=1.24.0`, `rapidocr-onnxruntime>=1.3.0`, `python-docx>=1.1.0`, `Pillow>=10.0.0`
- **ML & Vector Search:** `scikit-learn>=1.5.0`, `joblib>=1.4.0`, `numpy>=1.26.0`, `sentence-transformers>=3.0.0`, `faiss-cpu>=1.8.0`, `requests>=2.31.0`
- **Database:** Built-in Python `sqlite3`

---

## Prerequisites

- **Python 3.12+** (tested on Python 3.12 on Windows)
- **Ollama** installed locally from [https://ollama.com](https://ollama.com)
- Local CPU or GPU memory sufficient for running `qwen3:4b` (~2.5 GB model download)

---

## Setup & Installation

### 1. Clone the repository and create a virtual environment

```bash
git clone <your-repo-url>
cd MediTrack
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Install and start Qwen3:4B in Ollama

```bash
ollama pull qwen3:4b
ollama serve
```

*(MediTrack uses `qwen3:4b` by default for all AI tasks via `http://localhost:11434/api/chat`. Optional backup `llama3.2:3b` is configured with `allow_backup_fallback: false` and is never triggered automatically.)*

---

## Running the Application

```bash
streamlit run app.py
```

When you open MediTrack in your browser:
1. **Sign In or Create Account:** You can register a new household account under **Create Account**, or click **Open Demo Family Account** (`demo@meditrack.local` / `meditrack123`) to explore the synthetic demonstration profile (**Eleanor Vance**).
2. **Manage Family Profiles:** Add or switch family member profiles from the sidebar (**Profiles**) or Home screen (**Switch / Add Profile**).
3. **Connect Ollama (if offline):** Use the sidebar **Connect Ollama** button or any agent page status bar to launch/reconnect local Ollama directly from the UI.

---

## Running Tests

Run the full offline test suite (`unittest`):

```bash
python -m unittest discover -s tests -v
```

*(By default, 2 live-Ollama integration tests are skipped in offline mode. To run them against a live local Ollama daemon with `qwen3:4b`, set `MEDITRACK_RUN_LIVE_OLLAMA=1` before running the command above.)*

---

## Project Folder Structure

```text
MediTrack/
├── app.py                              # Streamlit entrypoint, auth gate, sidebar & routing
├── config.py                           # Runtime paths, model defaults, RAG constants
├── database.py                         # SQLite schema, additive migrations, seed & CRUD helpers
├── meditrack_config.json               # Local Ollama and agent slot configuration
├── ollama_client.py                    # Reusable Ollama /api/chat client & JSON validation
├── services.py                         # Service layer, notifications, read-only DB preview
├── ui_theme.py                         # Minimal healthcare UI CSS & badge/card helpers
├── views.py                            # Login, Profiles, Home, 3 Agents, & Database Viewer UI
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Excludes DBs, patient uploads, FAISS indexes, secrets
├── .streamlit/
│   └── config.toml                     # Streamlit light theme settings
├── agents/
│   ├── __init__.py
│   ├── prescription_agent.py           # Agent 1: OCR + Qwen extraction + human review gate
│   ├── appointment_guardian.py         # Agent 3: RF no-show risk + booking/goal extraction
│   └── personal_health_memory.py       # Agent 4: Document indexing + FAISS + RAG Q&A
├── utils/
│   ├── __init__.py
│   ├── ocr_processor.py                # PyMuPDF + RapidOCR text extraction
│   ├── prescription_parser.py          # Qwen3:4B structured prescription JSON normalization
│   ├── appointment_preprocessing.py    # 17 leak-free Kaggle RF features
│   ├── document_extractor.py           # Multi-format page-preserving text extraction
│   ├── document_chunker.py             # Section-aware overlapping text chunker
│   ├── embedding_service.py            # all-MiniLM-L6-v2 + offline n-gram fallback
│   └── vector_store.py                 # Patient-isolated FAISS IndexIDMap2 store
├── models/
│   ├── appointment_no_show_model.pkl   # Pre-trained Random Forest model (rf-noshow-v1.0)
│   └── appointment_model_metrics.json  # Cleaning report & test evaluation metrics
└── tests/
    ├── test_app_foundation.py
    ├── test_appointment_guardian.py
    ├── test_appointment_guardian_ui.py
    ├── test_frontend_redesign.py
    ├── test_ocr_processor.py
    ├── test_ollama_client.py
    ├── test_personal_health_memory.py
    ├── test_prescription_agent.py
    └── test_prescription_ui.py
```

---

## Database & Local File Storage

- **Automatic Initialization:** On first launch, `initialize_database(seed_if_empty=True)` in `database.py` creates `meditrack.db` locally and populates one **synthetic demonstration patient** (`Eleanor Vance`) attached to the demo login (`demo@meditrack.local`).
- **Tables Created:** `accounts`, `patients`, `medications`, `appointments`, `appointment_predictions`, `pending_actions`, `medical_documents`, `document_chunks`, `chat_history`, `follow_up_tasks`, and `agent_activity_logs`.
- **Excluded Runtime Artifacts:** `meditrack.db` (plus `-wal`/`-shm` files), uploaded files under `uploads/`, and patient FAISS vector indexes under `data/vector_store/` are intentionally excluded via `.gitignore` so personal health records and generated files are never committed to Git.

---

## Dataset & Trained Model Information

- **Dataset:** Trained on the **Kaggle Medical Appointment No Shows** dataset (`KaggleV2-May-2016.csv`). The raw CSV is excluded via `.gitignore` and is not needed at runtime because the trained model artifact is included in `models/`.
- **Preprocessing & Leakage Prevention (`utils/appointment_preprocessing.py`, `models/appointment_model_metrics.json`):**
  - `110,527` raw rows -> `110,516` retained (`6` dropped invalid ages, `5` dropped negative lead times); `88,412` train / `22,104` test rows (`20.19%` positive no-show rate).
  - Uses 17 temporal, lead-time, and historical attendance features; excludes sensitive demographic/chronic condition columns (`Gender`, `Scholarship`, `Neighbourhood`, `Hipertension`, `Diabetes`, `Alcoholism`, `Handcap`).
- **Evaluation Metrics (`models/appointment_model_metrics.json`):**
  - ROC-AUC: **`0.7342`** | Brier Score: **`0.142`**
  - Default threshold (`0.50`): Accuracy `0.803`, Precision `0.6236`, Recall `0.0605`, F1 `0.1103`
  - Optimal threshold (`0.27`): Accuracy `0.6875`, Precision `0.343`, Recall `0.5988`, F1 `0.4362`

---

## Limitations & Healthcare Safety Disclaimer

- **Not Medical Advice:** MediTrack is an educational/demonstration healthcare coordination tool. It does **not** diagnose medical conditions, prescribe medications, recommend dosage adjustments, or replace qualified clinicians.
- **Human Verification Required:** Extracted prescription fields always require explicit human approval before saving. Allergy and duplicate checks are informational review alerts only.
- **Statistical Estimates & No Automated Messaging:** Appointment no-show predictions reflect historical scheduling correlations, not certainties. Reminder approval stores user authorization in SQLite only and **never sends SMS messages automatically**.
- **Local CPU Performance:** Running `qwen3:4b` locally on CPU typically takes ~30–90 seconds per request on cold model load; first-time `all-MiniLM-L6-v2` download also requires temporary internet access unless using the built-in offline n-gram fallback.
- **Synthetic Demonstration Data:** Pre-seeded demonstration data is 100% synthetic and intended solely for testing and demonstration.

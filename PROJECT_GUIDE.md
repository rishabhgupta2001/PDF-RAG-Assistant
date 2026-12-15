# PDF RAG Assistant — Project Documentation & Complete Guide

**An Intelligent Multimodal Document & Image Question-Answering System**

| Project Attribute | Details |
| :--- | :--- |
| **Project Name** | PDF RAG Assistant (Modular Production RAG Application) |
| **Core Purpose** | Upload PDFs, images, or notes and ask questions in plain English—receiving accurate, real-time answers backed by exact page citations |
| **Supported Files** | PDF (`.pdf`), Images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`), Markdown (`.md`), Plain Text (`.txt`) |
| **AI & Vision Engine** | Google Gemini (`gemini-flash-lite-latest`) for answer generation, follow-up understanding, and diagram/scan reading |
| **Local Search Engines** | Hugging Face `all-MiniLM-L6-v2` (text meaning), `clip-ViT-B-32` (image meaning), Okapi BM25 (exact keywords), ChromaDB (persistent storage) |
| **Architecture** | Modular Python backend (`src/`), FastAPI REST/SSE API (`src/api/`), and Dual-Pane Streamlit Web UI (`app.py`) |

---

## Table of Contents
1. [Project Overview: What It Is & Why It Matters](#1-project-overview-what-it-is--why-it-matters)
2. [Key Features & Showcase Highlights](#2-key-features--showcase-highlights)
3. [Technology Stack: What We Used & Why](#3-technology-stack-what-we-used--why)
4. [Complete Project Folder & File Map](#4-complete-project-folder--file-map)
5. [How the Project Works: End-to-End Architecture](#5-how-the-project-works-end-to-end-architecture)
6. [Deep Dive: Every Module & Stage (With File References)](#6-deep-dive-every-module--stage-with-file-references)
   - [Stage A: Configuration & Logging](#stage-a-configuration--logging)
   - [Stage B: Adaptive Document & Image Loading](#stage-b-adaptive-document--image-loading)
   - [Stage C: Text Cleaning & Normalization](#stage-c-text-cleaning--normalization)
   - [Stage D: Smart Chunking & Page Tracking](#stage-d-smart-chunking--page-tracking)
   - [Stage E: Local Embeddings & Vector Database (ChromaDB)](#stage-e-local-embeddings--vector-database-chromadb)
   - [Stage F: Conversational Follow-Up Understanding](#stage-f-conversational-follow-up-understanding)
   - [Stage G: 4-Way Hybrid Search & Ranking Fusion](#stage-g-4-way-hybrid-search--ranking-fusion)
   - [Stage H: Reranking & Duplicate Removal](#stage-h-reranking--duplicate-removal)
   - [Stage I: Truthful Prompting, Gemini AI & Safety Guardrails](#stage-i-truthful-prompting-gemini-ai--safety-guardrails)
   - [Stage J: Unified Pipeline Orchestrator](#stage-j-unified-pipeline-orchestrator)
   - [Stage K: FastAPI Backend & Streaming Endpoints](#stage-k-fastapi-backend--streaming-endpoints)
   - [Stage L: Dual-Pane Interactive Web UI](#stage-l-dual-pane-interactive-web-ui)
7. [Step-by-Step: How This Project Is Built From Scratch](#7-step-by-step-how-this-project-is-built-from-scratch)
8. [Presentation Walkthrough & Running Notes](#8-presentation-walkthrough--running-notes)

---

## 1. Project Overview: What It Is & Why It Matters

### The Everyday Problem
Suppose you have a 100-page PDF manual, a set of lecture slides packed with diagrams, scanned documents, or research notes. Finding one exact detail—or understanding how a flowchart works—normally means scrolling endlessly through pages.

Standard AI chatbots cannot solve this reliably on their own for two reasons:
1. **They do not have your private files.** They cannot see your reports, slides, or images unless a system feeds that information to them.
2. **They can guess (hallucinate).** When a normal AI does not know an answer, it may still sound confident and invent facts.

### How Our Project Solves It (The "Open-Book Exam" Approach)
**PDF RAG Assistant** uses a technique called **RAG (Retrieval-Augmented Generation)**. Think of RAG like giving a very smart assistant an **open-book exam**:
- Instead of asking the AI to answer from memory, the system **first searches your uploaded documents** to pull out the exact paragraphs, tables, and diagrams related to your question.
- It then hands **only those verified excerpts** to **Google Gemini** with a strict rule: *"Answer strictly using these pages, and tell the user which page each fact came from."*
- Finally, the web interface displays your **document on the left** and the **AI chat on the right** (inspired by Google's *NotebookLM*). When the AI gives an answer, you can click any citation button (**"Jump to P.X"**) to flip directly to that page—with the matching sentence **highlighted in yellow**.

---

## 2. Key Features & Showcase Highlights

| Feature | What It Does for the User |
| :--- | :--- |
| **Dual-Pane Split Screen** | Shows your PDF, image, or text on the left (45%) and the live AI conversation on the right (55%), with a one-click toggle to Full Chat mode. |
| **Reads Diagrams & Scanned Pages** | Unlike basic PDF tools that skip pictures, our system detects pages with diagrams, charts, or scans and uses **Gemini Vision AI** to read and describe every block, arrow, and table. |
| **Click-to-Jump Yellow Highlights** | Every answer includes expandable source cards with relevance scores. Clicking **Jump to Page** flips the viewer to that exact page and highlights the quoted passage in yellow. |
| **4-Way Hybrid Search** | Searches by **meaning** (semantic vectors), **exact words** (BM25 keywords), **visual diagrams** (CLIP cross-modal search), and **document overview** (summary shortcut) all at once. |
| **Follow-Up Conversation Memory** | Remembers recent messages so if you ask *"Explain it in detail"*, it automatically rewrites *"it"* into the actual topic before searching. |
| **Real-Time Word Streaming** | Answers appear smoothly word-by-word as Gemini writes them, rather than making the user wait for the entire response. |
| **100% Free Local Indexing** | Converting text and images into searchable vectors happens locally on your computer's CPU with zero embedding API fees. |
| **One-Click Report Export** | Exports the entire Q&A session and all verified page citations into a clean Markdown report file. |

---

## 3. Technology Stack: What We Used & Why

All dependencies are listed in [requirements.txt](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/requirements.txt) and organized into clear layers:

### A. Interactive Web Interface (Frontend)
- **Streamlit (`streamlit`)** — Powers the entire web application ([app.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/app.py)) using pure Python. It provides the two-column split view, file uploader, PDF slide viewer tabs, chat feed, streaming text display, and export button.
- **Requests (`requests`)** — Allows the Streamlit interface to communicate with the FastAPI backend over HTTP when the API server is running.

### B. Backend Web API & Data Validation
- **FastAPI (`fastapi`)** — A high-speed Python web framework ([src/api/main.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/api/main.py)) that exposes clean REST endpoints, auto-generates interactive API documentation at `/docs`, and supports real-time Server-Sent Events (SSE) streaming.
- **Uvicorn (`uvicorn[standard]`)** — The web server engine that runs FastAPI.
- **Pydantic v2 & `pydantic-settings`** — Enforces strict data validation on every API request/response ([src/api/schemas.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/api/schemas.py)) and safely loads project settings from `.env` ([src/config/settings.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/config/settings.py)).
- **Python-Multipart (`python-multipart`)** — Enables file uploads through FastAPI endpoints.

### C. Artificial Intelligence (Generation & Vision)
- **Google Gemini (`langchain-google-genai` and `google-genai`)**:
  - **Text & Reasoning:** Writes final grounded answers and rewrites conversational follow-up questions using `ChatGoogleGenerativeAI` ([src/generation/llm.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/generation/llm.py)).
  - **Vision AI:** Reads diagrams, flowcharts, tables, and scanned PDF pages into structured Markdown text via `google.genai.Client` ([src/ingestion/loaders.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/ingestion/loaders.py)).
  - **Model Resilience:** Uses `gemini-flash-lite-latest` by default and automatically switches to a fallback model if a quota limit (`429`) or deprecated model error occurs.

### D. Local Search Intelligence (Free & Private on CPU)
- **Hugging Face `sentence-transformers/all-MiniLM-L6-v2`** (with `langchain-huggingface` & `torch`) — Converts every text passage into a list of **384 numbers** (a vector representing meaning). Because it runs locally on the CPU ([src/embeddings/embedder.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/embeddings/embedder.py)), indexing large PDFs costs nothing.
- **CLIP (`clip-ViT-B-32`)** — Projects both images and text queries into a shared **512-number vector space** ([src/embeddings/image_embedder.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/embeddings/image_embedder.py)), allowing a text question to match visual diagrams and figures directly.
- **ChromaDB (`chromadb` & `langchain-community`)** — A persistent local database stored in `data/chroma_db` ([src/vectorstore/client.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/vectorstore/client.py)) that remembers indexed documents and images even after restarting the server.
- **Custom Okapi BM25 Engine** ([src/retrieval/bm25.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/retrieval/bm25.py)) — A fast, self-contained keyword matching engine that complements meaning-based search whenever users ask about exact names, acronyms, or codes.

### E. Document Reading, Splitting & Rendering
- **PyMuPDF (`pymupdf`)** — Reads PDF text, detects embedded images on every page, renders pages into high-resolution PNG images (150 DPI during indexing, 140 DPI in the viewer), and draws yellow highlight boxes over cited sentences.
- **pypdf (`pypdf`)** — Built-in backup PDF parser in case PyMuPDF encounters an issue.
- **Pillow (`PIL`)** — Handles image loading and RGB conversion for Vision AI and CLIP.
- **LangChain Text Splitters (`langchain-text-splitters`)** — Splits long text cleanly into overlapping chunks without cutting sentences awkwardly.

---

## 4. Complete Project Folder & File Map

The project follows a clean, modular design where each folder has one clear responsibility:

```text
PDF-RAG-Assistant-/
├── .env                               # Secret API key (GOOGLE_API_KEY) and tuning settings
├── .gitignore                         # Keeps temporary folders, .venv, and .env out of Git
├── requirements.txt                   # List of all Python libraries needed to run the project
├── README.md                          # Quick-start technical summary
├── PROJECT_GUIDE.md / .docx           # Complete project documentation
├── app.py                             # Dual-pane Streamlit Web User Interface (924 lines)
│
├── data/                              # Automatically created runtime storage
│   ├── raw/                           # Original uploaded files (for left-pane inline preview)
│   ├── extracted_images/              # Saved images and rendered PDF page snapshots
│   └── chroma_db/                     # Persistent ChromaDB vector database on disk
│
└── src/                               # Modular backend engine
    ├── config/
    │   ├── settings.py                # Central configuration loaded from .env
    │   └── logging_config.py          # Clean timestamped logging setup
    │
    ├── ingestion/                     # Reading, cleaning, and splitting documents
    │   ├── loaders.py                 # Adaptive PDF (text + Vision), Image, Markdown, TXT loaders
    │   ├── cleaners.py                # Unicode & whitespace cleanup
    │   └── chunkers.py                # Splits pages into 1,000-char chunks with page metadata
    │
    ├── embeddings/                    # Converting text and images into searchable vectors
    │   ├── embedder.py                # Text embedder (all-MiniLM-L6-v2, 384 dimensions)
    │   └── image_embedder.py          # Visual CLIP embedder (clip-ViT-B-32, 512 dimensions)
    │
    ├── vectorstore/                   # Saving and searching vectors
    │   ├── base.py                    # Abstract blueprint so databases can be swapped easily
    │   └── client.py                  # ChromaDB implementation (text + image collections)
    │
    ├── retrieval/                     # Finding the best answers inside documents
    │   ├── query_transform.py         # Rewrites follow-up questions using chat history
    │   ├── bm25.py                    # Exact-keyword search engine (Okapi BM25)
    │   ├── retriever.py               # 4-way Hybrid Retriever + Reciprocal Rank Fusion
    │   └── reranker.py                # Deduplicates and scores top passages
    │
    ├── generation/                    # Writing truthful, cited answers
    │   ├── prompts.py                 # Strict grounded instructions & citation formatter
    │   ├── llm.py                     # Google Gemini wrapper (streaming + quota fallback)
    │   └── guardrails.py              # Final check ensuring answers have valid backing
    │
    ├── pipeline/
    │   └── rag_pipeline.py            # Master orchestrator connecting all stages
    │
    └── api/                           # Web API layer for external clients & Swagger docs
        ├── main.py                    # FastAPI server setup, CORS, and health check
        ├── dependencies.py            # Shared singleton providers for API routes
        ├── schemas.py                 # Data models for requests and responses
        └── routes/
            ├── documents.py           # Upload, list, view raw file, and delete endpoints
            └── chat.py                # Standard and SSE streaming Q&A endpoints
```

---

## 5. How the Project Works: End-to-End Architecture

The entire system operates in **two clear phases**: first **indexing** the uploaded file so it becomes searchable, and second **answering** user questions in real time.

### Phase 1: Document Upload & Indexing Flow
```mermaid
flowchart TD
    A["User Uploads File<br/>(PDF, Image, MD, TXT)"] --> B["Save raw copy to data/raw/"]
    B --> C["DocumentLoader<br/>(src/ingestion/loaders.py)"]
    C -->|".md / .txt"| D["Decode UTF-8 Text"]
    C -->|"Standalone Image"| E["Save to data/extracted_images/<br/>CLIP Vector + Gemini Vision Text"]
    C -->|".pdf (PyMuPDF)"| F{"Inspect Each Page"}
    F -->|"Category A: Pure Text"| G["Extract Native Text"]
    F -->|"Category B: Scan / Diagram (<150 chars)"| H["Render PNG (150 DPI)<br/>CLIP Vector + Gemini Vision"]
    F -->|"Category C: Mixed Text + Image"| I["Native Text +<br/>CLIP Vector + Gemini Vision"]
    D --> J["clean_documents()<br/>(src/ingestion/cleaners.py)"]
    E --> J
    G --> J
    H --> J
    I --> J
    J --> K["DocumentChunker<br/>(1000 chars, 200 overlap)"]
    K --> L["Embedder (all-MiniLM-L6-v2)<br/>384-dim Vectors"]
    L --> M[("ChromaDB Persistent Store<br/>data/chroma_db<br/>rag_documents + rag_images")]
```

### Phase 2: Question Answering & Citation Flow
```mermaid
flowchart TD
    Q["User Asks Question in Chat"] --> QT["QueryTransformer<br/>(Rewrites follow-up if needed)"]
    QT --> R{"HybridRetriever<br/>(src/retrieval/retriever.py)"}
    R -->|"If summary query"| S1["Fetch First 6 Chunks"]
    R -->|"Meaning search"| S2["ChromaDB Dense Search<br/>(weight = 1.0)"]
    R -->|"Keyword search"| S3["BM25 Lexical Search<br/>(weight = 0.8)"]
    R -->|"Visual search"| S4["CLIP Cross-Modal Search<br/>(weight = 1.0, dist < 0.45)"]
    S1 --> RRF["Reciprocal Rank Fusion (RRF)"]
    S2 --> RRF
    S3 --> RRF
    S4 --> RRF
    RRF --> RR["Reranker<br/>(Deduplicate + Normalize Score + Top-N)"]
    RR --> FC["format_context()<br/>Build [Source #N] Context + Citations"]
    FC --> LLM["GeminiLLM (Streaming)<br/>Strict Grounded System Prompt"]
    LLM --> UI["Stream Answer to Chat UI<br/>+ Clickable Page Citations<br/>+ Yellow PDF Highlight"]
```

---

## 6. Deep Dive: Every Module & Stage (With File References)

### Stage A: Configuration & Logging
- **Files:** [src/config/settings.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/config/settings.py), [src/config/logging_config.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/config/logging_config.py), [.env](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/.env)
- **What it does in simple terms:** Acts as the control panel of the entire application. Instead of scattering secret API keys or numbers across dozens of files, everything lives in one central `Settings` class that automatically reads `.env`.
- **Key settings configured here:**
  - Server address: `host = "0.0.0.0"`, `port = 8000`
  - AI model: `gemini_model = "gemini-flash-lite-latest"`, `gemini_temperature = 0.2` (low temperature keeps answers factual and focused), `gemini_max_output_tokens = 2048`
  - Local embedding model: `sentence-transformers/all-MiniLM-L6-v2` running on `cpu`
  - Storage location: `chroma_persist_directory = "data/chroma_db"`, collection `rag_documents`
  - Splitting & search defaults: `chunk_size = 1000`, `chunk_overlap = 200`, `retrieval_top_k = 4`, `similarity_threshold = 0.0`
- **Logging:** `setup_logging()` prints clean, timestamped status logs showing exact file, function, and line number while muting noisy background libraries (`chromadb`, `torch`, `httpx`).

---

### Stage B: Adaptive Document & Image Loading
- **File:** [src/ingestion/loaders.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/ingestion/loaders.py) (`DocumentLoader`, `describe_image_with_vision()`)
- **What it does in simple terms:** Reads whatever file the user uploads and turns every page into clean, readable text—even if a page is a photo, a chart, or a scanned slide.
- **How PDFs are smartly handled page by page (`_load_pdf_from_bytes`):**
  Using **PyMuPDF**, the loader inspects every page and chooses the fastest, smartest strategy:
  1. **Category A — Pure Text Pages (`>= 150` characters, no embedded images):** Extracts the digital text directly in milliseconds.
  2. **Category B — Visual / Scanned Pages (`< 150` characters with images or empty text):** Assumes the page is a scan, title slide, or diagram.
  3. **Category C — Mixed Pages (`>= 150` characters AND contains images):** Keeps the regular text **and** also inspects the diagrams on that page.
- **What happens on Visual & Mixed pages (Categories B & C):**
  - Renders the page as a crisp `150` DPI PNG image and saves it under `data/extracted_images/{filename}_p{page_num}.png`.
  - Computes a **CLIP visual fingerprint** (512 numbers) and saves it into ChromaDB's `rag_images` collection.
  - Uses parallel processing (`ThreadPoolExecutor`, up to `4` pages at a time) to send those page images to **Gemini Vision**, which transcribes all visible text verbatim, explains every flowchart arrow and system block, and turns tables/charts into clean Markdown tables.
- **Standalone Images & Text Files:**
  - Images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`) are saved, embedded with CLIP, and transcribed by Gemini Vision (`_load_image_from_bytes`).
  - Text files (`.md`, `.markdown`, `.txt`, `.text`) are decoded as UTF-8 (`_load_text_from_bytes`).
  - If PyMuPDF ever fails on a corrupted PDF, `DocumentLoader` automatically falls back to `pypdf.PdfReader`.

---

### Stage C: Text Cleaning & Normalization
- **File:** [src/ingestion/cleaners.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/ingestion/cleaners.py) (`clean_text()`, `clean_documents()`)
- **What it does in simple terms:** Tidies up messy text extracted from PDFs before saving it.
- **Exact steps:**
  1. Fixes special joined characters (such as `ﬁ` → `fi`) using Unicode `NFKC` normalization.
  2. Removes invisible control characters and null bytes.
  3. Standardizes line endings (`\r\n` → `\n`), collapses repeated spaces/tabs into single spaces, and limits blank gaps to clean paragraph breaks (`\n\n`).
  4. Drops any page that turns out to be completely empty after cleaning.

---

### Stage D: Smart Chunking & Page Tracking
- **File:** [src/ingestion/chunkers.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/ingestion/chunkers.py) (`DocumentChunker`)
- **What it does in simple terms:** Instead of stuffing an entire 100-page PDF into the AI at once, `DocumentChunker` cuts the text into **bite-sized index cards (chunks)** so the search engine can pinpoint exact paragraphs.
- **How it splits smartly:**
  - Uses `RecursiveCharacterTextSplitter` with **`chunk_size = 1000` characters** and **`chunk_overlap = 200` characters**.
  - Splits at natural boundaries in priority order: paragraph breaks (`"\n\n"`), line breaks (`"\n"`), sentences (`". "`), words (`" "`), and characters.
  - **Why 200-character overlap matters:** Keeping a small overlap between consecutive cards ensures an important sentence sitting right at a cut point never loses half its context.
- **Metadata stamped onto every chunk:** `filename`, `page_number`, `total_pages`, `doc_type`, `chunk_id` (e.g., `report.pdf_p3_c12`), `chunk_index`, `total_chunks_in_doc`, and `char_count`. This tracking is what allows the chat to cite **exact page numbers**.

---

### Stage E: Local Embeddings & Vector Database (ChromaDB)
- **Files:** [src/embeddings/embedder.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/embeddings/embedder.py), [src/embeddings/image_embedder.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/embeddings/image_embedder.py), [src/vectorstore/base.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/vectorstore/base.py), [src/vectorstore/client.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/vectorstore/client.py)
- **What it does in simple terms:** Converts text and images into numerical coordinates of meaning ("embeddings") and stores them in a permanent smart filing cabinet (**ChromaDB**) on your hard drive.
- **How the pieces fit together:**
  - **`Embedder`** (`all-MiniLM-L6-v2`): Turns text chunks into **384 normalized numbers** locally on CPU. Uses a **Singleton** (`get_instance()`) so the AI model loads once in memory and stays fast.
  - **`ImageEmbedder`** (`clip-ViT-B-32`): Turns both images and text queries into **512 normalized numbers** in the same vector space so text questions can match diagrams.
  - **`BaseVectorStore`**: Defines an abstract blueprint of database actions (`add_documents`, `similarity_search_with_score`, `delete_by_source`, etc.), keeping the codebase clean and easy to upgrade.
  - **`ChromaVectorStore`**: Stores data permanently inside `data/chroma_db` across two separate collections:
    - `rag_documents` for text chunks
    - `rag_images` for CLIP visual embeddings (using cosine HNSW similarity)
  - **Duplicate Prevention:** When re-uploading a file with the same name, `add_documents()` automatically deletes old chunks for that file first so you never get stale or repeated answers.

---

### Stage F: Conversational Follow-Up Understanding
- **File:** [src/retrieval/query_transform.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/retrieval/query_transform.py) (`QueryTransformer`)
- **What it does in simple terms:** Understands follow-up questions in a natural conversation.
- **Example:** If you first ask *"What is QLoRA?"* and next ask *"How does it reduce memory?"*, searching the database for the vague word *"it"* would fail.
- **How it solves this:**
  1. `transform()` cleans extra spaces and repeated `?` or `!` marks.
  2. `is_follow_up()` detects short queries (`<= 4` words) or reference words like `"it"`, `"this"`, `"that"`, `"they"`, `"tell me more"`, `"the first"`.
  3. If prior chat messages exist, `contextualize_query()` looks at the **last 4 messages** and asks Gemini to rewrite the question into a complete, self-contained search query (e.g., *"How does QLoRA reduce memory?"*). When this happens, the UI shows `Context: "..."` beneath the answer.

---

### Stage G: 4-Way Hybrid Search & Ranking Fusion
- **Files:** [src/retrieval/retriever.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/retrieval/retriever.py) (`HybridRetriever`), [src/retrieval/bm25.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/retrieval/bm25.py) (`BM25Retriever`)
- **What it does in simple terms:** Instead of relying on just one way to search a document, the system acts like a team of four specialists working together:
  1. **Overview Specialist (`is_summary_query`):** Detects broad questions (*"summarize"*, *"overview"*, *"agenda"*, *"what is this pdf about"*) and immediately grabs the **first 6 opening chunks** (`get_initial_chunks`) sorted by page order.
  2. **Meaning Specialist (Dense Vector Search):** Searches ChromaDB for passages whose *meaning* matches the question (`all-MiniLM-L6-v2`). Finds *"car"* even if you searched *"automobile"*.
  3. **Exact-Word Specialist (Okapi BM25 Lexical Search):** Builds an in-memory keyword index (`k1=1.5`, `b=0.75`) that automatically syncs whenever document counts change. Essential for finding exact acronyms, numbers, or technical terms.
  4. **Visual Diagram Specialist (CLIP Search):** Converts your question into a CLIP vector and checks `rag_images` for matching figures or slides (cosine distance `< 0.45`).
- **Merging Results Fairly (Reciprocal Rank Fusion — RRF):**
  Combines Dense Search (`weight = 1.0`), BM25 (`weight = 0.8`), and CLIP Visual Search (`weight = 1.0`) using:
  $$RRF Score = sum( weight / (60 + rank) )$$
  Passages ranked highly across multiple search methods automatically rise to the very top.

---

### Stage H: Reranking & Duplicate Removal
- **File:** [src/retrieval/reranker.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/retrieval/reranker.py) (`Reranker`)
- **What it does in simple terms:** Acts as a final quality filter before sending passages to Gemini.
- **Exact actions:**
  1. **Deduplicates** overlapping hits by comparing the first 100 characters of each passage so the same paragraph isn't shown twice.
  2. **Normalizes scores** into an easy-to-read `0.00` to `1.00` relevance score (`1 / (1 + max(0, distance))`).
  3. Drops anything below `similarity_threshold`, sorts highest-to-lowest, and keeps the top `N` passages (`max(k_val, 6)` in the pipeline).

---

### Stage I: Truthful Prompting, Gemini AI & Safety Guardrails
- **Files:** [src/generation/prompts.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/generation/prompts.py), [src/generation/llm.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/generation/llm.py), [src/generation/guardrails.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/generation/guardrails.py)
- **How truthfulness & reliability are enforced:**
  1. **Formatted Evidence (`format_context`):** Labels every retrieved passage clearly (`[Source #1: filename (Page X)]`) and builds the structured citation cards shown in the UI.
  2. **Strict System Rules (`SYSTEM_PROMPT`):** Instructs Gemini to answer **only** from the supplied context, cite page numbers, format clearly with Markdown headings and bullets, and honestly say *"I could not find the answer in the provided document."* if the answer is absent.
  3. **Smart LLM Wrapper (`GeminiLLM`):** Supports normal responses, async responses, and live word-by-word streaming. Automatically maps retired model names (`RETIRED_MODELS`) and switches to a fallback model (`_get_fallback_client()`) if Google returns a quota (`429`) or service error.
  4. **Final Safety Check (`Guardrails.validate_and_filter`):** Verifies the answer isn't blank, confirms retrieved citations exist, and flags whether the answer was grounded (`is_grounded = True`) or a polite refusal (`is_grounded = False`).

---

### Stage J: Unified Pipeline Orchestrator
- **File:** [src/pipeline/rag_pipeline.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/pipeline/rag_pipeline.py) (`RAGPipeline`)
- **What it does in simple terms:** Acts as the **project manager** coordinating every module above through one clean interface:
  - `index_document()` / `index_file_from_path()` — Runs Load → Clean → Chunk → Embed → Store.
  - `query()` — Full async Q&A with Guardrails (for `POST /api/v1/chat`).
  - `query_stream()` — Async token streaming (for FastAPI SSE).
  - `query_stream_sync()` — Real-time synchronous streaming with live status updates (for Streamlit).
  - `list_documents()`, `delete_document()`, `clear_all()`, `count()` — Knowledge-base management.

---

### Stage K: FastAPI Backend & Streaming Endpoints
- **Files:** [src/api/main.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/api/main.py), [src/api/dependencies.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/api/dependencies.py), [src/api/schemas.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/api/schemas.py), [src/api/routes/documents.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/api/routes/documents.py), [src/api/routes/chat.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/src/api/routes/chat.py)
- **What it provides:** A production-ready web API with automatic interactive documentation at `http://localhost:8000/docs`, CORS support, and shared singleton dependencies.

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Returns application name, version, status, and documentation URLs |
| `GET` | `/health` and `/api/v1/health` | Health check showing total indexed chunks and distinct documents |
| `POST` | `/api/v1/documents/upload` | Uploads a PDF, image, Markdown, or TXT file, saves to `data/raw/`, and indexes it |
| `GET` | `/api/v1/documents` | Lists all indexed document names and total chunk count |
| `GET` / `HEAD` | `/api/v1/documents/raw/{filename}` | Streams the original file inline so the browser can display PDFs and images |
| `DELETE` | `/api/v1/documents/clear-all` | Clears all documents and vectors from ChromaDB |
| `DELETE` | `/api/v1/documents/{filename}` | Removes a specific document's vectors and its raw file |
| `POST` | `/api/v1/chat` | Sends a question and returns JSON with `answer`, `citations`, `model`, and `is_grounded` |
| `POST` | `/api/v1/chat/stream` | Streams live answer tokens over Server-Sent Events (`token`, `citations`, `done`) |

---

### Stage L: Dual-Pane Interactive Web UI
- **File:** [app.py](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/app.py)
- **How the user interacts with everything:**
  1. **Hybrid Startup Mode:** Automatically checks `http://localhost:8000/health` on launch. If FastAPI is running, it displays `Online (FastAPI)`; if not, it seamlessly switches to `Online (In-Process)` so the entire app still works with a single command.
  2. **Private Session State:** Each new browser session starts clean (`session_docs = []`), ensuring users only view documents they uploaded in their session.
  3. **Left Pane — Interactive Document Viewer (45% width):**
     - Page controls: `Prev`, `Page X of Y`, `Next`, and `Go to` page input.
     - **High-Res Slide View tab:** Renders the PDF page at `140` DPI via PyMuPDF and **highlights cited text in bright yellow** (`add_highlight_annot`).
     - **Native PDF Embed tab:** Embeds the full PDF inside an HTML `<iframe>` opened directly to `#page={page_num}`.
     - Also displays standalone images and `.md` / `.txt` previews cleanly.
  4. **Right Pane — Conversational Chat Feed (55% width):**
     - Streams responses smoothly word-by-word (`fluid_word_stream`).
     - Displays expandable **`View Source Citations`** cards with relevance scores, quoted excerpts, and **`Jump to P.X`** buttons that jump the left pane straight to the cited page.
     - Displays a metric pill showing response time, grounding status, citation count, and rewritten context query.
     - Includes a bottom action bar to **Upload Doc/Img** (add or replace), **Export** a complete Markdown report (`generate_chat_report()`), **Clear** the session, and filter questions to **All Documents** or a single selected file.

---

## 7. Step-by-Step: How This Project Is Built From Scratch

If you are explaining **how a developer builds this system from zero to final app**, it follows 8 clear build stages:

1. **Stage 1 — Environment & Configuration:** Set up the Python virtual environment (`.venv`), list dependencies in `requirements.txt`, add `GOOGLE_API_KEY` to `.env`, and create `settings.py` + `logging_config.py`.
2. **Stage 2 — Document Readers & Cleaners:** Write `loaders.py` to extract text from PDFs/text files and use Gemini Vision for diagrams/scans, then add `cleaners.py` and `chunkers.py` to produce clean 1,000-character chunks tagged with page numbers.
3. **Stage 3 — Local AI Embedders:** Implement `embedder.py` (`all-MiniLM-L6-v2` for text) and `image_embedder.py` (`clip-ViT-B-32` for images) using singletons so models load only once.
4. **Stage 4 — Persistent Database:** Define `BaseVectorStore` and implement `ChromaVectorStore` in `data/chroma_db` with dual collections for text and images.
5. **Stage 5 — Search & Ranking Engine:** Build `query_transform.py` for follow-ups, `bm25.py` for exact keywords, `retriever.py` to fuse 4 search signals via RRF, and `reranker.py` to clean and rank the top passages.
6. **Stage 6 — Grounded AI Generation:** Create `prompts.py` (anti-hallucination rules), `llm.py` (Gemini streaming + automatic fallback), and `guardrails.py` (citation verification).
7. **Stage 7 — Orchestration & Web API:** Combine all modules inside `RAGPipeline` (`rag_pipeline.py`) and expose them via FastAPI (`src/api/`).
8. **Stage 8 — Dual-Pane Frontend:** Build `app.py` in Streamlit with side-by-side PDF viewing, yellow citation highlighting, live word streaming, and Markdown report export.

---

## 8. Presentation Walkthrough & Running Notes

### How to Present This Project in 2 Minutes
> *"PDF RAG Assistant is an AI-powered Document & Image Question-Answering web app inspired by NotebookLM. Instead of letting an AI guess answers from memory, our system reads your uploaded PDFs, diagrams, and images, indexes both text and visuals locally in ChromaDB using free Hugging Face and CLIP models, and uses a 4-way Hybrid Search engine to locate the exact supporting passages. Google Gemini then streams a strictly grounded answer on the right half of the screen, while clickable page citations let you jump straight to the yellow-highlighted proof on the PDF viewer on the left."*

### Recommended Live Demo Order (3–5 Minutes)
1. **Show the Upload Card:** Upload a multi-page PDF that contains both text and at least one diagram or chart.
2. **Demonstrate Split View:** Point out the PDF rendered on the left and the chat feed on the right.
3. **Ask an Overview Question:** Type *"Summarize this document"* to show the summary shortcut and clean structured response.
4. **Ask a Specific Question + Click Citation:** Ask about a detail or diagram on a later page, open **View Source Citations**, and click **Jump to P.X** to showcase the automatic page flip and yellow text highlight.
5. **Ask a Follow-Up:** Ask *"Explain that in more detail"* to show the conversational query rewriting (`Context: "..."`).
6. **Show Export & Optional Swagger API:** Click **Export** to download the Markdown report (and optionally open `http://localhost:8000/docs` if running FastAPI).

### Running & Environment Notes
- **Virtual environment:** All project libraries are installed in `.venv` (not `.venv312`).
- **Required API key:** `GOOGLE_API_KEY` must be configured in [.env](file:///c:/Flutter%20Project/PDF-RAG-Assistant-/.env).
- **Commands (running via `python.exe -m ...` avoids Windows Application Control blocking unsigned `.exe` wrappers like `streamlit.exe` and `uvicorn.exe`):**
  - **Standalone Streamlit UI:**
    ```powershell
    .\.venv\Scripts\python.exe -m streamlit run app.py
    ```
  - **FastAPI Backend (optional, run in a separate terminal before Streamlit):**
    ```powershell
    .\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
    ```
- **Windows Smart App Control / Application Control Note:** Standard Python ML packages (`numpy`, `scipy`, `torch`, `pymupdf`) ship unsigned native `.pyd`/`.dll` extensions on Windows. On systems where Windows Application Control blocks unsigned `.pyd` files, the app should be run under a policy/environment that allows Python native extensions (such as WSL2 or Docker).

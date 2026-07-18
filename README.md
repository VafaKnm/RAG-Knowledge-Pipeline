# RAG Knowledge Pipeline

A production-oriented FastAPI pipeline for preparing heterogeneous knowledge sources for Retrieval-Augmented Generation (RAG).

This service ingests documents, media files, and FAQ Excel files, then converts them into structured, metadata-rich vector points stored in Qdrant.

## Overview

This project provides a complete ingestion and indexing layer for a multi-tenant RAG chatbot.

It supports:

- PDF documents
- TXT documents
- DOCX documents
- Audio files
- Video files
- FAQ Excel files

The service handles:

- OCR for document pages
- ASR for audio/video files
- Semantic chunking
- Transcript chunking
- FAQ query expansion
- Metadata generation
- Embedding generation
- Qdrant vector indexing
- Job-based tracking
- Source replacement
- Tenant-safe retrieval

## Main Pipelines

### Document Pipeline

```text
PDF/TXT/DOCX
→ PDF conversion or rendering
→ page-level OCR
→ semantic chunking
→ metadata generation
→ embedding
→ Qdrant upsert
```

### Media Pipeline

```text
Audio/Video
→ ASR transcription
→ transcript chunking
→ metadata generation
→ embedding
→ Qdrant upsert
```

### FAQ Excel Pipeline

```text
FAQ Excel
→ read question/answer rows
→ FAQ enrichment
→ query expansion
→ metadata generation
→ embedding
→ Qdrant upsert
```

## Key Features

- FastAPI-based ingestion API
- Job-based architecture
- Status, logs, artifacts, and stage tracking for every job
- Multi-tenant Qdrant design using `customer_id`
- Single shared Qdrant collection
- Source replacement by `customer_id + source_id`
- Page-level OCR retry with exponential backoff
- Semantic document chunking with boundary matching
- Deterministic fallback chunking to avoid data loss
- ASR-specific chunking for audio/video transcripts
- FAQ expansion with stable `faq_group_id`
- Compact retrieval endpoint
- Mandatory tenant filtering during retrieval
- Production-safe `.gitignore` for runtime artifacts and uploaded files

## Architecture

```text
Client
  |
  v
FastAPI Ingestion Service
  |
  |-- Document Pipeline
  |     |-- PDF conversion/rendering
  |     |-- OCR
  |     |-- Semantic chunking
  |
  |-- Media Pipeline
  |     |-- ASR
  |     |-- Transcript chunking
  |
  |-- FAQ Pipeline
        |-- Excel reader
        |-- FAQ expansion
        |-- Metadata generation

  |
  v
Embedding Service
  |
  v
Qdrant Vector Store
```

## Multi-Tenancy Model

The service uses one shared Qdrant collection:

```text
knowledge_chunks_qwen3_embedding_8b_v1
```

All indexed points include tenant and source identifiers:

```json
{
  "customer_id": "tenant-id",
  "source_id": "stable-source-id",
  "source_type": "pdf|txt|docx|audio|video|faq"
}
```

Retrieval must always filter by `customer_id`.

This allows one Qdrant collection to safely store data for multiple customers.

## Source Replacement Model

Every source is identified by:

```text
customer_id + source_id
```

If a file or FAQ Excel is uploaded again with the same `customer_id` and `source_id`, previous Qdrant points for that source are deleted and replaced with the new version.

This makes source updates simple and deterministic.

## Job-Based Processing

Every ingestion request creates a `job_id`.

Runtime artifacts are stored under:

```text
storage/jobs/{job_id}/
```

A job may contain:

- original uploaded file
- converted PDF
- page images
- OCR text
- ASR text
- SRT file
- chunks JSON
- FAQ expansion artifacts
- Qdrant upsert result
- metadata
- logs

These runtime artifacts are intentionally ignored by Git.

## Job Stages

Each job tracks its pipeline stages.

Example FAQ job:

```json
{
  "received": "completed",
  "converted": "not_applicable",
  "ocr": "not_applicable",
  "asr": "not_applicable",
  "chunking": "not_applicable",
  "faq_reading": "completed",
  "faq_expansion": "completed",
  "embedding": "completed",
  "qdrant_upsert": "completed"
}
```

Example document job:

```json
{
  "received": "completed",
  "converted": "completed",
  "ocr": "completed",
  "asr": "not_applicable",
  "chunking": "completed",
  "faq_reading": "not_applicable",
  "faq_expansion": "not_applicable",
  "embedding": "completed",
  "qdrant_upsert": "completed"
}
```

Example media job:

```json
{
  "received": "completed",
  "converted": "not_applicable",
  "ocr": "not_applicable",
  "asr": "completed",
  "chunking": "completed",
  "faq_reading": "not_applicable",
  "faq_expansion": "not_applicable",
  "embedding": "completed",
  "qdrant_upsert": "completed"
}
```

## Main API Endpoints

### Create Document/Audio/Video Ingestion Job

```http
POST /api/v1/knowledge/document-jobs
```

Supported file types:

- `.pdf`
- `.txt`
- `.docx`
- `.wav`
- `.mp3`
- `.m4a`
- `.ogg`
- `.flac`
- `.mp4`
- `.mov`
- `.avi`
- `.mkv`
- `.webm`

Example:

```bash
curl -X POST "http://localhost:9070/api/v1/knowledge/document-jobs" \
  -F "customer_id=1" \
  -F "source_id=test_pdf_001" \
  -F "source_type=pdf" \
  -F "file=@sample.pdf;type=application/pdf"
```

### Create FAQ Excel Ingestion Job

```http
POST /api/v1/knowledge/faq-excel-jobs
```

Expected Excel format:

| Column | Meaning |
|---|---|
| A | Question |
| B | Answer |

Example:

```bash
curl -X POST "http://localhost:9070/api/v1/knowledge/faq-excel-jobs" \
  -F "customer_id=1" \
  -F "source_id=main_faq" \
  -F "expand_count=25" \
  -F "file=@faq.xlsx;type=application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
```

### Get Job Status

```http
GET /api/v1/knowledge/jobs/{job_id}
```

### Get Job Logs

```http
GET /api/v1/knowledge/jobs/{job_id}/logs
```

### Get OCR Text

```http
GET /api/v1/knowledge/jobs/{job_id}/ocr-text
```

### Get ASR Text

```http
GET /api/v1/knowledge/jobs/{job_id}/asr-text
```

### Get Saved Chunks

```http
GET /api/v1/knowledge/jobs/{job_id}/chunks
```

### Get FAQ Expansion Artifacts

```http
GET /api/v1/knowledge/jobs/{job_id}/faq-expanded
GET /api/v1/knowledge/jobs/{job_id}/faq-points
```

### Resume Indexing

```http
POST /api/v1/knowledge/jobs/{job_id}/resume-indexing
```

Use this when OCR/ASR and chunking succeeded, but embedding or Qdrant upsert failed.

### Inspect One Source in Qdrant

```http
GET /api/v1/vector-store/sources/{customer_id}/{source_id}
```

### Delete One Source from Qdrant

```http
DELETE /api/v1/vector-store/sources/{customer_id}/{source_id}
```

### Compact Retrieval Search

```http
POST /api/v1/retrieval/search-compact
```

Example:

```json
{
  "customer_id": "1",
  "query": "سوال کاربر",
  "limit": 5
}
```

## Payload Design

### Document/Media Point Payload

Typical document or media chunk payload:

```json
{
  "customer_id": "1",
  "source_id": "source-id",
  "source_type": "pdf",
  "source_name": "file.pdf",
  "point_type": "document_chunk",
  "chunk_id": "chunk-id",
  "chunk_index": 1,
  "title": "Chunk title",
  "summary": "Chunk summary",
  "keywords": ["keyword1", "keyword2"],
  "chunk_metadata": {
    "topic": "main topic",
    "content_type": "paragraph"
  },
  "text": "Full chunk text",
  "embedding_text": "Text used for embedding",
  "embedding_model": "qwen3-embedding:8b",
  "ingestion_job_id": "job-id"
}
```

### FAQ Point Payload

Typical FAQ payload:

```json
{
  "customer_id": "1",
  "source_id": "main_faq",
  "source_type": "faq",
  "source_name": "faq.xlsx",
  "point_type": "faq_original",
  "faq_group_id": "stable-group-id",
  "faq_row_number": 2,
  "faq_question_index": 1,
  "faq_question_type": "original",
  "question": "User question",
  "original_question": "Original FAQ question",
  "answer": "FAQ answer",
  "title": "FAQ title",
  "summary": "FAQ summary",
  "keywords": ["keyword1", "keyword2"],
  "chunk_metadata": {
    "content_type": "faq",
    "topic": "main topic",
    "intent": "user intent"
  },
  "text": "سوال: ...\nپاسخ: ...",
  "embedding_text": "Question text",
  "embedding_model": "qwen3-embedding:8b",
  "ingestion_job_id": "job-id"
}
```

## External Services

This project expects the following external services.

### BotEngine / LLM / OCR

Used for:

- document chunk boundary detection
- metadata generation
- FAQ expansion
- OCR via vision model

Important environment variables:

```text
BOTENGINE_BASE_URL
BOTENGINE_API_KEY
LLM_MODEL
OCR_MODEL
```

### Embedding Service

Used for vector generation.

Default model:

```text
qwen3-embedding:8b
```

Important environment variables:

```text
EMBEDDING_BASE_URL
EMBEDDING_ENDPOINT
EMBEDDING_MODEL
```

### ASR Service

Used for audio/video transcription.

Important environment variables:

```text
ASR_SERVICE_BASE_URL
ASR_PROCESS_ENDPOINT
```

### Qdrant

Used as the vector store.

Important environment variables:

```text
QDRANT_URL
QDRANT_API_KEY
QDRANT_COLLECTION
QDRANT_DISTANCE
```

## Environment Variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Then update URLs, API keys, and model names.

Example:

```text
APP_NAME="RAG Knowledge Pipeline"
APP_HOST=0.0.0.0
APP_PORT=9070

BOTENGINE_BASE_URL=http://botengine.example.com/v1
BOTENGINE_API_KEY=replace-with-your-api-key
BOTENGINE_TIMEOUT_SECONDS=300

LLM_MODEL=Qwen3-Next-80B-A3B-Instruct
OCR_MODEL=Qwen3-VL-235B-A22B-Instruct

ASR_SERVICE_BASE_URL=http://127.0.0.1:8040
ASR_PROCESS_ENDPOINT=/process-audio/
ASR_TIMEOUT_SECONDS=1800

EMBEDDING_BASE_URL=http://127.0.0.1:11434/v1
EMBEDDING_ENDPOINT=/embeddings
EMBEDDING_MODEL=qwen3-embedding:8b
EMBEDDING_TIMEOUT_SECONDS=120

QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
QDRANT_COLLECTION=knowledge_chunks_qwen3_embedding_8b_v1
QDRANT_DISTANCE=Cosine

PDF_OCR_DPI=300
PDF_CHUNK_PAGES=8

OCR_PAGE_MAX_RETRIES=5
OCR_PAGE_RETRY_BACKOFF_SECONDS=15
OCR_PAGE_RETRY_BACKOFF_MULTIPLIER=2

MAX_LLM_INPUT_CHARS=55000
TARGET_CHUNK_CHARS=2000
MIN_CHUNK_CHARS=600
OVERLAP_CHARS=160
CHUNKING_MAX_RETRIES=3
LANGUAGE=fa

BATCH_SIZE=16
```

## Installation

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

## Run

Using the provided script:

```bash
./run.sh
```

Or directly:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 9070
```

API docs:

```text
http://localhost:9070/docs
```

## Qdrant

The service expects Qdrant to be available.

Example local URL:

```text
http://localhost:6333
```

The collection is created automatically during the first successful upsert if it does not already exist.

## Runtime Artifacts

Runtime files are stored under:

```text
storage/jobs/{job_id}/
```

These files can include:

- uploaded original files
- converted PDFs
- rendered page images
- OCR text
- ASR text
- SRT files
- final chunks
- FAQ expansion artifacts
- Qdrant upsert results
- job metadata
- job logs

These files are ignored by Git and should not be committed.

## Security Notes

Do not commit:

- `.env`
- API keys
- customer files
- uploaded files
- OCR outputs
- ASR outputs
- generated chunks
- Qdrant storage
- job artifacts
- backup files
- cache files

Use `.env.example` for configuration documentation.

## Current Status

Implemented:

- Document ingestion pipeline
- Audio/video ingestion pipeline
- FAQ Excel ingestion pipeline
- Job-based tracking
- OCR retry
- Semantic chunking
- ASR transcript chunking
- FAQ query expansion
- Qdrant indexing
- Compact retrieval search
- Source inspection
- Source deletion
- Resume indexing from saved chunks

## Recommended Next Steps

Recommended improvements:

- Add `/rag/answer` endpoint
- Deduplicate FAQ retrieval results by `faq_group_id`
- Add customer-level source listing
- Add customer-level stats
- Add pagination for Qdrant scroll
- Add Dockerfile
- Add docker-compose for local deployment
- Add automated tests
- Add CI pipeline
- Add request authentication
- Add rate limiting
- Add structured monitoring metrics

## License

No license has been specified yet.

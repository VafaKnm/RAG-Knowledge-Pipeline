# RAG Knowledge Pipeline

A production-oriented **knowledge ingestion, semantic chunking, indexing, and retrieval pipeline** for Retrieval-Augmented Generation (RAG) systems.

This project is not just a basic `upload → embed → search` service. It is a multi-stage knowledge preparation engine that turns heterogeneous files into **structured, metadata-rich, relation-aware Qdrant points** for enterprise chatbots and AI agents.

The pipeline focuses on:

- reliable ingestion of documents, media files, and FAQ datasets
- OCR/ASR-based text extraction
- multi-stage semantic chunking
- parent/child context modeling
- source versioning and replacement
- tenant-safe Qdrant indexing
- compact, expanded, and priority-aware retrieval

---

## Why This Project Exists

Most RAG systems fail because the data preparation layer is too shallow:

```text
file → plain text → fixed-size chunks → embeddings
```

That approach often loses:

- document hierarchy
- headings and parent sections
- table/list context
- page boundaries
- semantic boundaries
- dependencies between chunks
- source version history
- domain-specific priorities

This project solves that by using a richer pipeline:

```text
source file
→ normalized identity
→ conversion / OCR / ASR
→ page-aware lines
→ layout-aware blocks
→ atomic semantic units
→ outline manifest
→ parent timeline validation + repair
→ parent-aware chunk packing
→ section path resolution
→ metadata enrichment
→ relation building
→ embedding
→ Qdrant indexing
→ retrieval with context expansion
```

---

## Core Capabilities

### 1. Multi-Source Ingestion

The service supports multiple knowledge source types:

| Source Type | Pipeline |
|---|---|
| PDF | document conversion/rendering + OCR + semantic chunking |
| TXT | text extraction + semantic chunking |
| DOC / DOCX | conversion + OCR/text extraction + semantic chunking |
| Audio | ASR + transcript chunking |
| Video | ASR + transcript chunking |
| FAQ Excel | FAQ row extraction + question expansion + vector indexing |

---

### 2. Job-Based Processing

Every ingestion request creates a `job_id`.

Each job is tracked independently with:

- status
- stage-level progress
- structured logs
- metadata
- artifacts
- stats
- traceback on failure
- resumable indexing from saved chunks

Runtime artifacts are stored under:

```text
storage/jobs/{job_id}/
```

Typical artifacts may include:

```text
original file
converted PDF
OCR text
ASR transcript
SRT output
final_chunks.json
expanded_faq.json
faq_points_preview.json
qdrant_upsert_result.json
metadata.json
logs.jsonl
```

---

## High-Level Architecture

```text
Client / Helper Service / Admin Tool
        |
        v
FastAPI Data Pipeline API
        |
        +-- Document Pipeline
        |     |
        |     +-- DOC/DOCX/PDF/TXT normalization
        |     +-- conversion / rendering
        |     +-- OCR
        |     +-- Hybrid Semantic Chunking v4
        |
        +-- Media Pipeline
        |     |
        |     +-- ASR
        |     +-- transcript chunking
        |
        +-- FAQ Pipeline
        |     |
        |     +-- Excel reader
        |     +-- FAQ expansion
        |     +-- FAQ vector point generation
        |
        v
Embedding Service
        |
        v
Qdrant Vector Store
        |
        v
Retrieval API
        |
        +-- compact search
        +-- expanded graph/context retrieval
        +-- priority-aware retrieval
```

---

## Data Pipeline Flow

### Document Pipeline

```text
PDF / TXT / DOC / DOCX
→ source identity normalization
→ revision_key generation
→ previous source cleanup
→ conversion / PDF rendering
→ OCR
→ Hybrid Semantic Chunking v4
→ chunk normalization
→ embedding generation
→ Qdrant upsert
→ artifact cleanup
```

Document jobs include pipeline metadata such as:

```json
{
  "data_pipeline": "document_rendered_ocr_internal_job_based",
  "ingestion_pipeline": "document_rendered_ocr_internal_job_based",
  "data_pipeline_job_id": "{job_id}",
  "ocr_job_id": "{job_id}",
  "chunking_job_id": "{job_id}",
  "ingestion_job_id": "{job_id}"
}
```

---

### Media Pipeline

```text
Audio / Video
→ source identity normalization
→ previous source cleanup
→ ASR transcription
→ transcript chunking
→ embedding generation
→ Qdrant upsert
→ artifact cleanup
```

Media jobs include ASR-related metadata such as:

```json
{
  "data_pipeline": "media_asr_internal_job_based",
  "asr_job_id": "{job_id}",
  "chunking_job_id": "{job_id}",
  "ingestion_job_id": "{job_id}",
  "vad_time_seconds": 12.5,
  "asr_total_time_seconds": 48.2
}
```

---

### FAQ Excel Pipeline

```text
FAQ Excel
→ read FAQ rows
→ extract question / answer pairs
→ generate expanded questions
→ group points by faq_group_id
→ embedding generation
→ Qdrant upsert
```

FAQ ingestion is useful for:

- support bots
- help desks
- knowledge bases
- product Q&A
- policy and procedure Q&A

---

## Hybrid Semantic Chunking v4

The strongest part of this project is the **multi-stage document chunking architecture**.

Instead of splitting text by fixed character size, the pipeline tries to preserve the logical structure of the document.

```text
OCR / DOCX text
→ page-aware lines
→ repeated header/footer detection
→ LLM layout parsing
→ block validation and repair
→ atomic unit construction
→ outline manifest generation
→ parent timeline agent
→ outline repair agent
→ parent-aware chunk optimizer
→ section resolver
→ metadata enrichment
→ relation builder
```

### Why This Matters

Enterprise documents often contain:

- nested sections
- policies
- procedures
- clauses
- instructions
- tables
- references
- numbered items
- repeated page headers/footers
- context that depends on previous sections

A simple chunker may split these incorrectly.

This pipeline tries to keep each chunk connected to:

- parent section
- current heading
- section path
- sibling chunks
- previous/next chunk
- context parent
- dependency chain
- outline node

---

## Chunking v4 Stages

### 1. Page-Aware Line Building

OCR output is normalized into page-aware lines so later stages can preserve page and line boundaries.

```text
raw OCR text
→ normalized text
→ page-aware lines
```

---

### 2. Header/Footer Detection

Repeated page headers and footers are detected and marked so they do not pollute semantic chunks.

```text
page lines
→ repeated header/footer stats
→ cleaner content stream
```

---

### 3. Layout Parsing

The layout parser identifies document blocks such as:

- headings
- paragraphs
- list items
- tables
- procedural blocks
- contextual blocks

---

### 4. Block Validation and Repair

The block validator checks parser output and repairs invalid or inconsistent block boundaries.

This reduces data loss and prevents invalid chunks from reaching Qdrant.

---

### 5. Atomic Unit Builder

Blocks are converted into atomic semantic units.

Atomic units preserve headings and semantic boundaries before the final chunk packing step.

```text
layout blocks
→ atomic units
```

---

### 6. Outline Manifest Builder

A clean outline manifest is built from atomic units.

This is used as a structured intermediate representation of the document.

```text
atomic units
→ outline manifest
```

---

### 7. Parent Timeline Agent

The parent timeline agent builds the hierarchy of parent sections.

This helps the pipeline understand where each chunk belongs.

```text
outline manifest
→ parent timeline
```

---

### 8. Outline Repair Agent

If the parent timeline is incomplete or inconsistent, the repair agent tries to fix it before the job continues.

If the parent structure remains invalid, the job can fail instead of silently producing low-quality chunks.

---

### 9. Parent-Aware Chunk Packing

Chunks are packed with hard parent boundaries.

This prevents a chunk from mixing content that belongs to unrelated parent sections.

```text
atomic units + parent timeline
→ parent-aware chunk candidates
```

---

### 10. Section Path Resolution

Each candidate chunk receives a final section path.

Example:

```json
{
  "section_path": [
    "Human Resources",
    "Recruitment Procedure",
    "Interview Evaluation"
  ]
}
```

---

### 11. Metadata Enrichment

The metadata agent enriches chunks with fields such as:

```json
{
  "topic": "Interview evaluation",
  "content_type": "procedure",
  "keywords": ["recruitment", "interview", "evaluation"],
  "entities": ["HR department"],
  "summary": "Guidelines for evaluating interview candidates."
}
```

---

### 12. Relation Building

The relation builder creates graph-like relationships between chunks and context parents.

Typical relation fields include:

```json
{
  "parent_id": "parent_001",
  "context_group_id": "group_001",
  "ancestor_ids": ["root", "section_01"],
  "sibling_ids": ["chunk_002", "chunk_003"],
  "prev_chunk_id": "chunk_004",
  "next_chunk_id": "chunk_006",
  "depends_on_previous": true
}
```

The pipeline includes a relation quality gate so relation-less chunks do not silently pass when relation mode is expected.

---

## Qdrant Point Model

The pipeline stores multiple point types in Qdrant.

### Child / Retrieval Chunk Points

These are the main searchable content chunks.

```json
{
  "customer_id": "idro",
  "source_id": "idro__helper__dakheli__L-BSS-WI-166-1.docx__abc123",
  "source_type": "docx",
  "source_name": "L-BSS-WI-166-1.docx",
  "revision_key": "L-BSS-WI-166",
  "point_type": "retrieval_child",
  "chunk_id": "chunk_00001",
  "chunk_index": 1,
  "text": "...",
  "embedding_text": "...",
  "section_path": ["..."],
  "parent_title": "...",
  "current_heading": "...",
  "summary": "...",
  "keywords": ["..."],
  "entities": ["..."]
}
```

---

### Context Parent Points

Context parent points represent higher-level document sections.

They help retrieval expand from a child chunk to the surrounding parent section.

```json
{
  "customer_id": "idro",
  "source_id": "source_001",
  "source_name": "policy.docx",
  "revision_key": "policy",
  "point_type": "context_parent",
  "context_unit_id": "ctx_00001",
  "title": "Recruitment Policy",
  "summary": "Parent-level summary of the recruitment policy.",
  "child_chunk_ids": ["chunk_00001", "chunk_00002"],
  "child_count": 2
}
```

---

### Positive Question Points

The system can generate and store positive question points for chunks.

These points improve recall by embedding likely user questions and linking them back to the target chunk.

```json
{
  "point_type": "positive_question",
  "positive_question": "What are the interview evaluation steps?",
  "target_chunk_id": "chunk_00001",
  "target_point_type": "retrieval_child",
  "source_name": "policy.docx",
  "revision_key": "policy"
}
```

This gives retrieval two ways to find the right content:

```text
user query
→ matches actual chunk text
or
→ matches generated positive question
→ resolves back to target chunk
```

---

## Source Identity and Revision Replacement

The pipeline supports deterministic replacement of revised documents.

Each source has:

```text
customer_id
source_id
source_name
revision_key
```

The `revision_key` is generated from the file name.

Examples:

```text
L-BSS-WI-166-1.docx → L-BSS-WI-166
L-BSS-WI-166-0.docx → L-BSS-WI-166
L-EFP-RG-102-2.docx → L-EFP-RG-102
L-EFP-RG-102.doc    → L-EFP-RG-102
```

For non-standard file names, the normalized file stem is used as the revision key.

Before ingesting a new file, the pipeline deletes old points by:

```text
1. customer_id + source_id
2. customer_id + source_name
3. customer_id + revision_key
```

Then the new file is indexed with the new `source_name` and `revision_key`.

This allows versioned documents to replace older versions even when the file name changes.

---

## Multi-Tenancy

All Qdrant points include:

```json
{
  "customer_id": "tenant-id"
}
```

All retrieval operations must filter by `customer_id`.

This allows one shared Qdrant collection to safely store knowledge for multiple customers.

---

## Qdrant Collection

Default collection:

```text
knowledge_chunks_qwen3_embedding_8b_v1
```

The service creates payload indexes for fields such as:

```text
customer_id
source_id
source_name
revision_key
source_type
point_type
embedding_model
chunking_job_id
ocr_job_id
faq_group_id
chunk_id
context_unit_id
parent_id
context_group_id
outline_id
```

---

## Retrieval Modes

### 1. Compact Search

Returns simple vector search hits with compact payloads.

```http
POST /api/v1/retrieval/search-compact
```

Useful for debugging and simple chatbot integration.

---

### 2. Expanded Search

Returns richer context around matching chunks.

```http
POST /api/v1/retrieval/search-expanded
```

Useful when the answer requires surrounding context, parent sections, or related chunks.

---

### 3. Priority Context Search

```http
POST /api/v1/retrieval/priority-context-search
```

This mode supports priority-aware retrieval.

Example priority labels:

```text
dakheli
khareji
hoquqi
```

This is useful when different document groups have different importance or when internal documents should be preferred over external sources.

---

## Canonical API Structure

The current canonical API groups are:

```text
/api/v1/data-pipeline/*
/api/v1/retrieval/*
```

Legacy aliases may exist for backward compatibility:

```text
/api/v1/knowledge/*
/api/v1/vector-store/*
```

New integrations should prefer `data-pipeline` and `retrieval`.

---

## Main API Endpoints

### Create Document / Media Ingestion Job

```http
POST /api/v1/data-pipeline/document-jobs
```

Multipart form fields:

| Field | Required | Description |
|---|---:|---|
| `file` | yes | Input file |
| `customer_id` | yes | Tenant/customer ID |
| `source_id` | no | Stable source ID |
| `source_type` | no | `pdf`, `txt`, `doc`, `docx`, `audio`, `video` |
| `extra_payload_json` | no | JSON payload added to Qdrant points |

Example:

```bash
curl -X POST "http://localhost:9074/api/v1/data-pipeline/document-jobs" \
  -F "customer_id=idro" \
  -F "source_id=test_doc_001" \
  -F "source_type=docx" \
  -F 'extra_payload_json={"priority":"dakheli"}' \
  -F "file=@/path/to/document.docx"
```

---

### Get Job Status

```http
GET /api/v1/data-pipeline/jobs/{job_id}
```

Example:

```bash
curl "http://localhost:9074/api/v1/data-pipeline/jobs/{job_id}"
```

---

### Get Job Logs

```http
GET /api/v1/data-pipeline/jobs/{job_id}/logs
```

Example:

```bash
curl "http://localhost:9074/api/v1/data-pipeline/jobs/{job_id}/logs"
```

---

### Get Saved OCR Text

```http
GET /api/v1/data-pipeline/jobs/{job_id}/ocr-text
```

---

### Get Saved ASR Text

```http
GET /api/v1/data-pipeline/jobs/{job_id}/asr-text
```

---

### Get Saved Chunks

```http
GET /api/v1/data-pipeline/jobs/{job_id}/chunks
```

---

### Resume Indexing From Saved Chunks

```http
POST /api/v1/data-pipeline/jobs/{job_id}/resume-indexing
```

Use this when OCR/ASR and chunking succeeded but embedding or Qdrant upsert failed.

Example:

```bash
curl -X POST "http://localhost:9074/api/v1/data-pipeline/jobs/{job_id}/resume-indexing"
```

---

### Inspect Source in Qdrant

```http
GET /api/v1/data-pipeline/vector-store/sources/{customer_id}/{source_id}
```

---

### Delete Source From Qdrant

```http
DELETE /api/v1/data-pipeline/vector-store/sources/{customer_id}/{source_id}
```

---

## Helper Data Ingest Service

The repository also includes a helper service for adding batches of new files from a server folder.

File:

```text
tools/helper_data_ingest_service.py
```

It accepts a folder path, scans files, assigns priority, builds revision keys, submits files to the main ingestion API, waits for each file to finish, and then runs positive-question backfill before moving to the next file.

Supported helper input files:

```text
.doc
.docx
.pdf
```

Default helper behavior:

```text
customer_id = idro
api_base = http://192.168.88.62:9074
dry_run = false
poll = true
stop_on_failure = true
treat_4_part_code_as_dakheli = true
```

Priority rule:

```text
a-bbb-cc-ddd-e → dakheli
a-bbb-cc-ddd   → dakheli
other files    → khareji
```

Run helper service:

```bash
uvicorn helper_data_ingest_service:app \
  --app-dir tools \
  --host 0.0.0.0 \
  --port 9075
```

Submit a folder:

```bash
curl -X POST "http://localhost:9075/api/v1/helper/folder-ingest" \
  -H "Content-Type: application/json" \
  -d '{
    "folder_path": "/home/n8n/idro/idro_files/original_files/baznegari",
    "recursive": false
  }'
```

---

## Positive Question Backfill

Positive questions improve retrieval recall by creating additional query-like vector points.

Run:

```bash
PYTHONPATH="$PWD" python3 tools/backfill_positive_questions.py \
  --customer-id idro \
  --apply \
  --batch-size 32
```

---

## Revision Key Backfill

For older indexed points that do not have `revision_key`, run:

```bash
PYTHONPATH="$PWD" python3 tools/backfill_revision_keys.py \
  --customer-id idro \
  --apply
```

---

## Example End-to-End Flow

```text
1. Upload DOCX file
2. Create job_id
3. Save original file under storage/jobs/{job_id}
4. Generate revision_key from source_name
5. Delete previous Qdrant points by source_id/source_name/revision_key
6. Convert/render document
7. Run OCR
8. Build page-aware lines
9. Parse layout blocks
10. Validate and repair blocks
11. Build atomic units
12. Build outline manifest
13. Build and repair parent timeline
14. Pack parent-aware chunks
15. Resolve section paths
16. Enrich metadata
17. Build relations
18. Generate embeddings
19. Upsert child/context points to Qdrant
20. Optionally generate positive question points
21. Retrieve using compact, expanded, or priority-aware search
```

---

## Running the Main API

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Start the API:

```bash
PYTHONPATH="$PWD" uvicorn app.main:app \
  --host 0.0.0.0 \
  --port 9074
```

Open docs:

```text
http://localhost:9074/docs
```

---

## Environment

Create `.env` from `.env.example` and configure:

```text
QDRANT_URL=
QDRANT_API_KEY=
QDRANT_COLLECTION=
QDRANT_DISTANCE=

EMBEDDING_BASE_URL=
EMBEDDING_MODEL=

OCR_BASE_URL=
ASR_BASE_URL=

BOTENGINE_BASE_URL=
BOTENGINE_API_KEY=
BOTENGINE_MODEL=
```

Do not commit `.env`.

---

## Repository Safety

Runtime files and customer data should not be committed.

Ignored examples:

```text
.env
storage/jobs/
storage/helper_ingest_jobs/
qdrant_backups/
*.doc
*.docx
*.pdf
*.xlsx
*.snapshot
```

---

## What Makes This Pipeline Different

This project adds several quality layers that typical RAG ingestion systems skip:

```text
version-aware source replacement
+ page-aware OCR normalization
+ layout-aware parsing
+ atomic semantic units
+ outline manifest generation
+ parent timeline validation
+ repair agents
+ hard parent-boundary chunk packing
+ section path resolution
+ metadata enrichment
+ parent/child/context relations
+ relation quality gates
+ positive-question vector points
+ priority-aware retrieval
```

The result is a knowledge pipeline designed for real-world enterprise documents where structure, context, and update safety matter as much as embeddings.

---

## License

Add your preferred license here.


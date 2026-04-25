# Semantic Image Search for Artworks

Semantic image retrieval system for searching historical artworks using natural language queries.  
Combines:
- CLIP dense retrieval (semantic similarity)
- BM25 sparse retrieval (keyword relevance)
- Hybrid ranking
- Metadata filtering (e.g. artist)
- FastAPI web interface

# 1. Setup

# Project Structure
```bash
project/
│
├── data/
│   ├── images/
│   └── caption.csv
│
├── src/
│   ├── app.py
│   ├── retrieval.py
│   ├── image_processing.py
│   ├── text_processing.py
│   ├── api.py
│   ├── ui.py
│   └── ...
│
├── ui.py
├── 
├── requirements.txt
└── README.md
```
# Setup

## Option 1 — Using pip

Create virtual environment:

```bash
python -m venv .venv
```

Activate environment:

Windows:
```bash
.venv\Scripts\activate
```

Linux/Mac:
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Option 2 — Using uv

Install uv (if not installed):

```bash
pip install uv
```

Create environment:

```bash
uv venv
```

Activate:

Windows
```bash
.venv\Scripts\activate
```

Linux/Mac
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
uv pip install -r requirements.txt
```

---

# Data Setup

Place images in:

```bash
data/images/
```

Place metadata file:

```bash
data/caption.csv
```

Expected CSV fields:

- id
- artist_name
- caption
- description

---

# Running the Application

## Start FastAPI backend

Run in Terminal:
this will initialize the datatransfet to UI
```bash
uvicorn api:app --reload
```

Backend starts at:

```bash
http://127.0.0.1:8000
```

---

## Launch Browser UI

In another terminal:

```bash
python ui.py
```

Then open in you Internet Exporer of your choise:

```bash
http://127.0.0.1:7860/
```

or custom UI endpoint if configured.

---

# First Run

If no saved index exists:

- image embeddings are computed
- BM25 index is built
- indices are saved automatically

Later runs load:

- image_embeddings.pt
- rows.pt
- bm25_index/

This makes startup faster.

---

# Rebuilding Index

If dataset changes:

Delete:

```bash
image_embeddings.pt
rows.pt
bm25_index/
```

Then restart:

```bash
uvicorn api:app --reload
```

Index will rebuild automatically.

---

# Example Query

Examples:

- deer
- house
- interior 

Optional artist filter:

```text
artist = Rembrandt
```

---

# Notes

- GPU is used automatically if CUDA is available.
- CPU fallback works as well.
- Pretrained model:
  - CLIP ViT-B/32 (OpenAI)

---

# System Architecture and Data Flow

## Retrieval Pipeline Overview

The system follows a hybrid retrieval pipeline:

```text
User Query
   ↓
Gradio UI (ui.py)
   ↓
FastAPI API (api.py)
/search endpoint
   ↓
SemanticImageSearchApp (app.py)
   ├── CLIP Retrieval
   ├── BM25 Retrieval
   └── Reciprocal Rank Fusion (RRF)
   ↓
Ranked Images Returned to UI
```

---

# Data Flow

## Offline Indexing Phase (first run)

```text
caption.csv + images/
      ↓
data_loader.py
      ↓
image_processing.py
(CLIP image embeddings)
      ↓
text_processing.py
(caption + description text)
      ↓
bm25_retrieval.py
(BM25 index creation)
      ↓
Saved indexes:
- image_embeddings.pt
- rows.pt
- bm25_index/
```

Precomputed indexes are reused on later runs.

---

## Online Search Phase

```text
User query
↓
CLIP text encoder
↓
Clip_retrieval.py
(cosine similarity search)

parallel

User query
↓
bm25_retrieval.py
(keyword retrieval)

↓
fusion.py
(RRF fusion)

↓
Top-k ranked results
```

---

# File Overview

## api.py
Main FastAPI backend.

Responsibilities:
- initializes retrieval system
- loads or builds indexes
- exposes `/search` endpoint
- serves images via `/images/...`

Acts as backend entry point.

---

## ui.py
Gradio frontend.

Responsibilities:
- search interface
- sends query to FastAPI backend
- displays retrieved images
- exposes thresholds and search modes

Acts as user interface.

---

## app.py
Core orchestration layer.

Responsibilities:
- loads CLIP model
- initializes all retrieval components
- builds/loads indices
- runs:
  - CLIP retrieval
  - BM25 retrieval
  - Hybrid retrieval with RRF fusion

Main retrieval engine.

---

## data_loader.py
Dataset loader.

Responsibilities:
- loads image metadata from CSV
- validates files
- builds dataset objects
- prepares rows for indexing

Input pipeline layer.

---

## image_processing.py
Image embedding generation.

Responsibilities:
- preprocess images
- encode images using CLIP
- normalize embeddings
- build embedding matrix

Produces dense vector index.

---

## text_processing.py
Text preparation layer.

Responsibilities:
- combines caption + description
- tokenizes text
- encodes text queries using CLIP

Used by CLIP retrieval and BM25 indexing.

---

## Clip_retrieval.py
Dense semantic retrieval.

Responsibilities:
- encodes user query
- computes cosine similarity
- ranks images by semantic relevance
- optional keyword penalty adjustment

Dense retrieval module.

---

## bm25_retrieval.py
Sparse lexical retrieval.

Responsibilities:
- build BM25 inverted index
- keyword search
- score lexical matches

Sparse retrieval module.

---

## fusion.py
Hybrid result fusion.

Responsibilities:
- combines CLIP and BM25 rankings
- Reciprocal Rank Fusion (RRF)
- final ranking

Hybrid ranking layer.

---

## filters.py
Metadata filtering.

Responsibilities:
- artist filtering
- subset retrieval before ranking

Optional retrieval constraints.

---

## main.py
Optional command-line interface.

Responsibilities:
- terminal-based querying
- debugging
- retrieval testing without UI

---

# Hybrid Retrieval Logic

Final ranking combines:

```text
Semantic similarity (CLIP)
+
Lexical relevance (BM25)
+
RRF fusion
=
Final results
```

Modes:

- clip
- bm25
- hybrid

Hybrid additionally intersects BM25 candidates with CLIP candidates before fusion.

---

# Stored Artifacts

Generated index files:

```text
image_embeddings.pt
rows.pt
bm25_index/
```

Purpose:

- avoid recomputing embeddings
- faster startup
- reusable retrieval index

# Implementation Checklist

## Completed

- [x] Data loading from `caption.csv`
- [x] Image loading from `data/images/`
- [x] CLIP model initialization
- [x] CLIP image embedding extraction
- [x] CLIP text-query embedding
- [x] CLIP semantic image retrieval
- [x] Cosine similarity ranking
- [x] BM25 index creation
- [x] BM25 keyword matching
- [x] Hybrid CLIP + BM25 retrieval
- [x] Reciprocal Rank Fusion ranking
- [x] Artist metadata filtering
- [x] CLIP score threshold
- [x] BM25 score threshold
- [x] FastAPI backend
- [x] `/search` API endpoint
- [x] Static image serving via `/images`
- [x] Gradio UI
- [x] Search mode selection: `clip`, `bm25`, `hybrid`
- [x] UI sliders for CLIP and BM25 thresholds
- [x] Display of retrieved images
- [x] Display of CLIP rank, BM25 rank, and score
- [x] Saving/loading image embeddings
- [x] Saving/loading BM25 index
- [x] Automatic index rebuilding if saved index is missing

## Not Completed / Future Work

- [ ] CLIP fine-tuning
- [ ] CNN training implementation
- [ ] Custom CNN retrieval model
- [ ] Hard positive / hard negative mining
- [ ] Contrastive loss training
- [ ] Triplet loss training
- [ ] GeM pooling implementation
- [ ] Learned image descriptor whitening
- [ ] Better detection of bad or irrelevant queries
- [ ] Better rejection of low-confidence results
- [ ] Query spelling correction
- [ ] Query expansion
- [ ] Better calibration of CLIP threshold
- [ ] Better calibration of BM25 threshold
- [ ] Evaluation with ground-truth relevance labels
- [ ] mAP / Recall@K evaluation
# DSAI 413 – Assignment 1: Multi-Modal RAG QA System

A production-grade **Multi-Modal Retrieval-Augmented Generation** system built with **ColPali** (vision-language late-interaction retrieval) that answers questions over visually-rich PDF documents — preserving tables, charts, figures, and layouts without any OCR or layout-detection pipeline.

## Dataset

**ESA (European Space Agency) Annual Reports** and **WHO Global Health Statistics** — publicly available, visually rich PDFs with orbital diagrams, budget tables, satellite imagery, and infographics.

- ESA: https://www.esa.int/About_Us/ESA_Publications/ESA_Annual_Report
- WHO: https://www.who.int/data/gho/publications/world-health-statistics

## Architecture

```
PDF corpus
    │
    ▼
pdf2image / pymupdf          ← render pages as images (no OCR)
    │
    ▼
ColPali / ColQwen2-v1.5      ← patch-level multi-vector embeddings
    │
    ▼
Qdrant vector store          ← multi-vector ANN index
    │ MaxSim late interaction
    ▼
Top-K page images            ← retrieved evidence
    │
    ├─► Gemini 1.5 Flash     ← VLM answer generation
    │
    ▼
Answer + page citations      ← grounded, citable responses
    │
    ▼
Streamlit UI                 ← interactive QA interface
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set API keys

```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY (free at aistudio.google.com)
```

### 3. Add PDFs

Place your PDFs in the `data/` folder:
```bash
ls data/
# esa_annual_report_2023.pdf
# who_world_health_statistics_2024.pdf
```

### 4. Ingest & index

```bash
python ingestion/ingest.py --pdf_dir data/ --index_name esa_who
```

### 5. Run the app

```bash
streamlit run app/streamlit_app.py
```

### 6. Run evaluation

```bash
python eval/benchmark.py --index_name esa_who
```

## Project Structure

```
dsai413_rag/
├── data/                    # Place your PDFs here
├── images/                  # Rendered page images (auto-generated)
├── ingestion/
│   ├── __init__.py
│   ├── pdf_renderer.py      # PDF → page images (pdf2image / pymupdf)
│   └── ingest.py            # Index PDFs with ColPali into Qdrant
├── retrieval/
│   ├── __init__.py
│   └── retriever.py         # MaxSim retrieval + optional hybrid BM25
├── generation/
│   ├── __init__.py
│   └── vlm_answerer.py      # Gemini Flash VLM answer generation
├── app/
│   └── streamlit_app.py     # Interactive QA UI
├── eval/
│   ├── __init__.py
│   ├── benchmark.py         # Evaluation runner
│   └── queries.json         # Benchmark query set
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   └── test_generation.py
├── report/
│   └── technical_report.md
├── requirements.txt
├── .env.example
└── README.md
```

## Evaluation Metrics

| Metric | Description |
|---|---|
| Recall@1/3/5 | % of queries where correct page is in top-K |
| MRR | Mean Reciprocal Rank across queries |
| Faithfulness | LLM-judged answer vs retrieved page content |
| Latency | End-to-end query time (retrieval + generation) |

## Key Design Choices

- **ColPali over text-only RAG**: Preserves visual context — charts, tables, figures — without brittle OCR pipelines
- **Late interaction (MaxSim)**: Each page is stored as a set of patch embeddings; query patches are scored against all page patches and the max similarity is aggregated
- **Qdrant multi-vector**: Natively supports ColPali's multi-vector format with built-in ANN search
- **Hybrid retrieval mode**: Optional BM25 + ColPali score fusion for queries where OCR text is reliable
- **Page-level citations**: Every answer includes the source document name and page number with a thumbnail

## Innovation Highlights

1. **Zero OCR pipeline**: ColPali treats each PDF page as a native image — no text extraction, no layout detection
2. **Hybrid retrieval toggle**: Users can switch between pure-visual (ColPali only) and hybrid (ColPali + BM25) in the UI
3. **Multi-document support**: Index multiple PDFs; citations include document name + page number
4. **Visual evidence panel**: Retrieved page thumbnails shown alongside the answer

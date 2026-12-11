# Vaani — Multilingual RV University SoCSE Assistant

Vaani is a multilingual, voice-enabled Retrieval-Augmented Generation (RAG)
assistant for RV University's School of Computer Science and Engineering (SoCSE).
It accepts text and speech queries in English, Hindi, and Kannada, retrieves
information from official university sources, and generates grounded answers with
source citations.

## Overview

This system implements an end-to-end voice-based RAG pipeline that:

1. **Accepts voice or text input** in English, Hindi, and Kannada
2. **Transcribes audio** using IndicConformer ASR models via Hugging Face
3. **Translates** only when required using Sarvam AI
4. **Retrieves relevant context** from RVU/SoCSE PDFs and approved webpages using FAISS
5. **Generates answers** using Cohere LLM API
6. **Presents citations** with source names and PDF page numbers where available
7. **Returns responses** through the Gradio interface

## Demo
A short demo video showing the end-to-end voice-based RAG pipeline in action: [Watch demo video](https://youtu.be/9qoRnADQV1Y)

## Architecture

```
┌─────────────┐
│ Audio Input │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│  ASR Service    │  (IndicConformer via Hugging Face)
│  (FastAPI)      │
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│   Translation   │  (Sarvam AI, when needed)
│ English/Hindi/ │
│ Kannada         │
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│  Vector Search  │  (FAISS HNSW, top-5)
│  + metadata     │
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│  LLM Generation │  (Cohere)
│  (Command R+)   │
└──────┬──────────┘
       │
       ▼
┌─────────────┐
│   Answer    │
└─────────────┘
```

### Data Flow

1. **Ingestion**: Supported documents in `rv_documents/` are discovered automatically.
   The source registry in `sources.json` also supports approved RVU and SoCSE
   webpages and official PDF URLs.

2. **Chunking**: Articles are split into 256-token chunks with 40-token overlap (~15.6%) using `tiktoken` for accurate tokenization. Chunks preserve semantic boundaries while ensuring continuity across splits.

3. **Embedding**: Each chunk is embedded using `all-mpnet-base-v2` via the `sentence-transformers` library, generating 768-dimensional vectors that capture semantic meaning for retrieval.

4. **Indexing**: Embeddings are stored in a FAISS HNSW index using normalized
   inner-product similarity, equivalent to cosine similarity. Chunk metadata
   includes source name, URL, document ID, page number, category, and text.

5. **Query Processing**: English queries are embedded directly. Hindi and Kannada
   queries are translated for retrieval, while the original language is retained
   for the final response.

6. **Generation**: Retrieved chunks are combined with the query using a RAG prompt template and sent to the Cohere LLM API.

## Design Justifications

### Embedding Model: `all-mpnet-base-v2`

Selected for its strong performance on the BEIR benchmark, particularly for Wikipedia retrieval tasks. The model performs well on Wikipedia text, which aligns with our knowledge base source. Uses 768-dimensional embeddings for a balance between quality and efficiency.

### Chunking Parameters

**Chunk Size: 256 tokens**

Wikipedia articles typically have paragraph breaks around 200-300 words, making 256 tokens align well with natural document structure. This size maintains semantic coherence while keeping chunks focused for retrieval. Smaller chunks (128 tokens) would fragment context and lose relationships between concepts; larger chunks (512 tokens) would reduce retrieval precision by including too much irrelevant information.

**Chunk Overlap: 40 tokens (~15.6%)**

Wikipedia articles often contain information that spans paragraph boundaries (e.g., a concept introduced in one paragraph and explained in the next). The 40-token overlap ensures continuity when sentences or concepts are split at chunk boundaries, preventing information loss. Less overlap risks losing context at splits, while more overlap wastes storage and computational resources.

### Vector Database: FAISS HNSW

FAISS was selected as the vector database because it provides efficient semantic similarity search while keeping the system lightweight and easy to reproduce. Unlike vector databases such as ChromaDB or Weaviate, FAISS does not require running a separate server or managing additional services, which reduces setup complexity and avoids environment-related issues. This makes it particularly suitable for a small, self-contained RAG pipeline where the focus is on retrieval quality rather than distributed deployment.

### ASR Model: IndicConformer via Hugging Face

The original NeMo implementation requires Linux and complex installation with CUDA toolkit and custom C++ extensions. The Hugging Face implementation uses standard `transformers` library and works across Windows, Linux, and macOS. The same model (`ai4bharat/indic-conformer-600m-multilingual`) is available on Hugging Face Hub with identical weights and architecture which is easier to setup and use which is why it is our choice.

### LLM: Cohere

Cohere was selected as it provides free tier access for development and testing.

### UI Framework: Gradio

Gradio provides native chat components and audio input support out of the box, requiring minimal setup compared to building a custom frontend or using Streamlit which lacks native chat components.

## Quick Start Guide

Get your voice-enabled RAG chatbot up and running in minutes!

### Prerequisites

- Python 3.8 or higher
- **FFmpeg** (required for audio processing)
- **Hugging Face account** with access to IndicConformer model (see below)
- API keys for:
  - **Sarvam AI** (translation) - [Get from Sarvam AI](https://sarvam.ai)
  - **Cohere** (LLM) - [Get from Cohere](https://dashboard.cohere.com/api-keys)

### Getting Access to IndicConformer Model

The IndicConformer ASR model is a **gated model** on Hugging Face, which means you need to request access before using it.

1. **Request Access:**
   - Visit the model page: [ai4bharat/indic-conformer-600m-multilingual](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual)
   - Click "Agree and access repository" or "Request access"
   - Accept the terms and share your contact information
   - Wait for approval (usually automatic or quick manual approval)

2. **Generate Hugging Face Access Token:**
   - Go to [Hugging Face Settings > Tokens](https://huggingface.co/settings/tokens)
   - Click "New token"
   - Select "Read" permission
   - Copy the generated token (you'll need this in the next step)

3. **Set the Token (one-time setup):**
   
   Set the `HF_TOKEN` environment variable. **This only needs to be done once** - it will be used by both the ASR service and UI service:
   ```bash
   # Linux/Mac
   export HF_TOKEN="your_huggingface_token"
   
   # Windows PowerShell
   $env:HF_TOKEN="your_huggingface_token"
   
   # Windows Command Prompt
   set HF_TOKEN=your_huggingface_token
   ```
   
   **Note:** If you're using a `.env` file (see step 4), you can add `HF_TOKEN=your_huggingface_token` to it instead.

### Installing FFmpeg

**Windows (Recommended - using Winget):**
```powershell
winget install ffmpeg
```
*Alternative: Download from [gyan.dev/ffmpeg/builds/](https://www.gyan.dev/ffmpeg/builds/), extract to `C:\FFmpeg`, and add `C:\FFmpeg\bin` to PATH.*

**Linux:**
```bash
sudo apt update && sudo apt install ffmpeg
```

**Mac:**
```bash
brew install ffmpeg
```

Verify installation: `ffmpeg -version`

### Installation

1. **Navigate to project directory:**
   ```bash
   cd rag_voice_chat
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *Alternative: Create virtual environment first: `python -m venv venv && venv\Scripts\activate` (Windows) or `python -m venv venv && source venv/bin/activate` (Linux/Mac)*

   The IndicConformer ASR model will download automatically from Hugging Face on first use (~600MB).

3. **Set API keys (choose one method):**

   **Option A: Using environment variables (Terminal/System level):**
   
   **Important:** Set these in the **same terminal** where you will run `run_ui.py`:
   ```bash
   # Linux/Mac
   export SARVAM_API_KEY="your_sarvam_key"
   export COHERE_API_KEY="your_cohere_key"
   
   # Windows PowerShell
   $env:SARVAM_API_KEY="your_sarvam_key"
   $env:COHERE_API_KEY="your_cohere_key"
   
   # Windows Command Prompt
   set SARVAM_API_KEY=your_sarvam_key
   set COHERE_API_KEY=your_cohere_key
   ```
   
   **Note:** The UI service (`run_ui.py`) needs these API keys. The ASR service doesn't need them, but it will use `HF_TOKEN` (which you already set in step 3 above) to download the model.

   **Option B: Using .env file:**
   ```bash
   # Copy the example file
   cp .env.example .env
   
   # Edit .env and add your API keys
   # On Windows, you can use notepad:
   notepad .env
   ```
   Then edit `.env` and add your keys:
   ```
   SARVAM_API_KEY=your_sarvam_key
   COHERE_API_KEY=your_cohere_key
   HF_TOKEN=your_huggingface_token
   ```
   
   **Note:** Environment variables take precedence over `.env` file if both are set.

### Setup Knowledge Base

Build the initial index from the local RVU PDFs and configured official sources:

```bash
python scripts/build_index.py
```

For an offline build using only local documents:

```powershell
python scripts\build_index.py --local-only
```

Add supported PDFs, DOCX, TXT, HTML, or CSV files to `rv_documents/`, or add
approved URLs to `sources.json`, then rerun the command.

### Run the Application

Open **two command prompts/terminals**:

**Terminal 1 - ASR Service:**
```bash
python scripts/run_asr_service.py
```

**Terminal 2 - UI:**
```bash
python scripts/run_ui.py
```

Visit `http://localhost:7860` in your browser.

### Usage

- **Voice**: Click 🎤 Record, select English, Hindi, or Kannada, then process audio
- **Text**: Select a response language, type a question, and press Enter
- **Citations**: Answers include source identifiers such as `[S1]` and page numbers

---

**Happy chatting! 🎤💬**

## Project Structure

```
rag_voice_chat/
├── data/
│   ├── wikipedia/
│   │   └── article.txt          # Downloaded Wikipedia articles
│   └── faiss_index/
│       ├── index.faiss          # FAISS vector index
│       └── metadata.json         # Chunk metadata
├── ingestion/
│   ├── sources.py               # Local PDF and approved URL ingestion
│   ├── chunking.py              # Token chunking
│   └── wiki_search.py           # Legacy Wikipedia ingestion
├── embeddings/
│   ├── embedder.py              # Sentence transformer wrapper
│   └── vector_store.py          # FAISS index management
├── asr/
│   ├── model.py                 # IndicConformer ASR logic (Hugging Face)
│   └── api.py                   # FastAPI ASR service
├── translation/
│   └── sarvam.py                # Sarvam translation API wrapper
├── llm/
│   └── cohere.py                # Cohere LLM client
├── rag/
│   └── pipeline.py             # RAG orchestration pipeline
├── ui/
│   └── app.py                  # Gradio chat UI
├── scripts/
│   ├── ingest_wikipedia.py      # CLI: Wikipedia ingestion
│   ├── build_index.py           # CLI: Build FAISS index
│   ├── run_asr_service.py      # CLI: Start ASR service
│   └── run_ui.py               # CLI: Start Gradio UI
├── config.py                   # Centralized configuration
├── sources.json                 # Approved RVU/SoCSE source registry
├── evaluation/
│   ├── test_cases.json          # 30 multilingual evaluation cases
│   ├── metrics.py               # Recall@5 and MRR helpers
│   └── wer.py                   # Language-wise WER helper
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variables template
└── README.md                   # This file
```

## Validation and Test Cases

The following implementation checks passed:

| Test | Result |
|---|---|
| Compile all Python modules with `python -m py_compile` | Passed |
| Import ASR, UI, ingestion, and index-builder entry points | Passed |
| Discover and extract local RVU PDFs | Passed |
| Build a local FAISS index from university documents | Passed |
| Retrieve metadata including source name and page number | Passed |
| Verify HNSW inner-product similarity configuration | Passed |
| Validate `sources.json` and the evaluation dataset as JSON | Passed |

The initial local build produced 153 metadata-aware chunks. Representative
evaluation cases include:

- English: “What are the examination rules?”
- Hindi: “CIE और SEE क्या हैं?”
- Kannada: “ಕೋರ್ಸ್ ನೋಂದಣಿ ಹೇಗೆ ಮಾಡುವುದು?”

The evaluation set contains 30 representative questions: 10 English, 10 Hindi, and 10 Kannada,
covering examination rules, progression, attendance, CIE/SEE, course
registration, calendars, curriculum, fees, student support, and grievances.
These cases are stored in `evaluation/test_cases.json`. Automated WER,
grounded-answer accuracy, and retrieval scores require recorded predictions and
human-verified transcripts; no unmeasured quality score is claimed here.

## Failure Analysis and Known Limitations

- **Unreadable source pages:** Some pages in `Progression-Policy.pdf` and
  `Frisking-Policy.pdf` are image-only/scanned PDFs. Normal text extraction/OCR
  cannot reliably read them, so the ingestion process reports those pages and
  does not index empty text. Answers requiring those pages may therefore state
  that the information is unavailable.
- **ASR errors:** Accents, background noise, code-switching, and university
  terminology can cause transcription errors. A human-verified audio set is
  required before reporting language-wise WER.
- **Translation errors:** Translating policy terms, course codes, CIE, SEE, and
  semester names can affect retrieval. English queries bypass translation.
- **Retrieval failures:** Missing or outdated source documents can produce
  incomplete answers. The assistant is instructed to admit insufficient context
  rather than invent policy details.
- **Citation failures:** Citations are generated from retrieved metadata, but
  incorrect retrieval can still surface an irrelevant official source.
- **External service failures:** Sarvam, Cohere, Hugging Face, and the ASR
  service may fail due to missing keys, rate limits, model access, network
  connectivity, or hardware constraints.
- **Language coverage:** Hindi and Kannada quality depends on the configured
  ASR and translation model capabilities. Kannada quality has not been certified
  with a measured WER result in this repository.
- **TTS:** Speech output is modular but is not yet enabled as a measured,
  production-ready feature for every supported language.

## Performance Notes

- **Index Building**: Depends on the number and size of local PDFs and configured webpages
- **Query Processing**: ~2-5 seconds per query (ASR + translation + retrieval + LLM)
- **Memory Usage**: ~2-4 GB for embeddings and FAISS index (depends on article size)
- **ASR Model Loading**: ~30-60 seconds on first run (model download and initialization)

This is an MVP implementation for demonstration and evaluation purposes.

## Acknowledgments

- **IndicConformer**: AI4Bharat, IIT Madras
- **Sarvam AI**: Translation API
- **Cohere**: LLM API
- **FAISS**: Facebook AI Similarity Search
- **Gradio**: UI framework
- **Hugging Face**: Model hosting and transformers library

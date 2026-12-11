# Quick Start Guide

Get your voice-enabled RAG chatbot up and running in minutes!

## Prerequisites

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

## Installation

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

## Setup Knowledge Base

1. **Download a Wikipedia article:**
   ```bash
   python scripts/ingest_wikipedia.py "Artificial Intelligence"
   ```

2. **Build the vector index:**
   ```bash
   python scripts/build_index.py
   ```

## Run the Application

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

## Usage

- **Voice**: Click 🎤 Record, speak in Hindi (or other Indian language), then Process Audio
- **Text**: Type your question and press Enter

---

**Happy chatting! 🎤💬**
# Vaani MVP (RVU SoCSE)

Vaani adapts this voice RAG pipeline for official RV University School of Computer
Science and Engineering information. It indexes PDFs in `rv_documents/` and the
approved URLs in [`sources.json`](./sources.json), preserving source metadata and
page numbers for citations.

## Indexing

Install dependencies, set `SARVAM_API_KEY` and `COHERE_API_KEY`, then run:

```powershell
python -m pip install -r requirements.txt
python scripts\build_index.py
```

The embedding path uses PyTorch and disables TensorFlow/Keras probing, so installing
the optional `tf-keras` compatibility package is not required for indexing.

Use `python scripts\build_index.py --local-only` when offline. Add supported PDFs,
DOCX, TXT, HTML, or CSV files under `rv_documents/`, or add an approved RVU/SoCSE
URL to `sources.json`, then rerun the command. A failed web source does not replace
the previous index; downloaded web documents are kept in `rv_documents\downloaded\`.

## Running

```powershell
python scripts\run_asr_service.py
python scripts\run_ui.py
```

The UI supports English, Hindi, and Kannada selection. Kannada and Hindi answers
require a working Sarvam API key; ASR language support depends on the installed
IndicConformer checkpoint and is not inferred as measured quality.

## Evaluation

`evaluation\test_cases.json` contains 30 representative cases (10 per language).
Record actual retrieved sources and answers in JSONL, then use
`evaluation.metrics.retrieval_metrics` for Recall@5/MRR. WER requires human-verified
reference transcripts and can be calculated with `evaluation.wer.compute`. No
metrics are reported until those inputs are supplied and measured.

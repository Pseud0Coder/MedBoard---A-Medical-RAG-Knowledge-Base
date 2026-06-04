# MedBoard Knowledge Query System

![MedBoard Knowledge Query System Screenshot](./screenshot.png)

MedBoard is a minimalist, web-based Retrieval-Augmented Generation (RAG) system designed to parse, index, and query medical literature.

## Architecture & Tech Stack

- **Frontend:** Vite + Svelte 5 + Vanilla CSS (Glassmorphism & Amber/Orange-accented theme).
- **Backend:** FastAPI (Python) web server.
- **Document Ingestion:** LlamaParse (Vision Mode) sequential column layout parser to preserve structure, tables, and sections.
- **Vector Database:** Local Qdrant instance.
- **Embeddings:** Local BAAI/bge-small-en-v1.5 text embedding model.
- **LLM Synthesis:** End-user configurable models (Google Gemini, OpenAI GPT, or Anthropic Claude).

---

## Getting Started

### 1. Backend Setup

Prerequisites: Python 3.10+

1. Navigate to the backend directory:
   ```bash
   cd backend
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r ../requirements.txt
   ```
4. Start the FastAPI server:
   ```bash
   python main.py
   ```
   The backend will run on `http://localhost:8000`.

### 2. Frontend Setup

Prerequisites: Node.js (v18+)

1. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```
2. Install dependencies:
   ```bash
   npm install
   ```
3. Start the Vite development server:
   ```bash
   npm run dev
   ```
   Open `http://localhost:5173` in your browser.

---

## API Key Requirements

This system runs purely on **end-user provided API keys** entered directly in the interface. There are no fallback keys stored on the backend or in environment variables.

### Obtaining API Keys

You will need to retrieve your own API keys from the respective provider dashboards:

- **Google Gemini API Key:** Get it from [Google AI Studio](https://aistudio.google.com/).
- **OpenAI API Key:** Get it from the [OpenAI API Keys Dashboard](https://platform.openai.com/api-keys).
- **Anthropic API Key:** Get it from the [Anthropic Console](https://console.anthropic.com/).
- **LlamaParse API Key:** Get it from the [LlamaCloud Dashboard](https://cloud.llamaindex.ai/).

1. **LLM Provider Key:** Input your API key for Google Gemini, OpenAI, or Anthropic in the Left Panel under **Configurations** depending on the selected provider.
2. **LlamaParse API Key:** Input your LlamaParse cloud key under **Configurations** to parse and index newly uploaded PDFs.


---

## Key Features

- **Your Library:** Shows all indexed PDFs. Hover over a document item to reveal the **delete bin icon**. Deleting a file displays a warning dialog and removes both the file from disk and its associated vector points from Qdrant.
- **Theme Toggle:** Toggle between Light and Dark mode using the sun/moon icon in the header.
- **Database Status:** Monitored via active polling; indicator lights display `DATABASE CONNECTED` or `DATABASE DISCONNECTED`.
- **Custom User Instructions:** Inject system-level custom guidelines that govern answer synthesis.
- **Query History:** Grouped neatly by General Queries and Structured Reports.
- **Documents in Query:** Dynamically displays exactly which documents and pages were referenced in the current chat view.

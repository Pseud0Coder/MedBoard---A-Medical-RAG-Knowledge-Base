# Role & Objective
You are an expert AI Engineer and Computational Linguist. Your task is to build a high-fidelity Proof of Concept (PoC) for a Retrieval-Augmented Generation (RAG) system tailored for an ENT surgeon. The system must ingest complex medical PDF journals, preserve document structure (including tables and multi-column layouts), and provide highly accurate, citation-backed answers to clinical queries.

# Context & Specifications
Please carefully review and internalize the architectural guidelines and agent definitions provided in the `@agents.md` file before writing any code. The routing, prompt chaining, and specific agent behaviors defined in that document must govern the orchestration of this pipeline.

# Tech Stack Requirements
*   **Orchestration:** LlamaIndex (Python)
*   **Ingestion:** LlamaParse (using Vision mode/Premium options to handle multi-column medical PDFs and extract complex tables as Markdown).
*   **Vector Database:** Qdrant (use the in-memory or local Docker version for this demo) configured for Hybrid Search (Dense vectors + Sparse BM25).
*   **Embeddings:** OpenAI `text-embedding-3-large`
*   **LLM Synthesis:** OpenAI GPT-4o

# Core Implementation Steps

1.  **Environment Setup & LlamaParse Integration:**
    *   Create a script to load environment variables (`OPENAI_API_KEY`, `LLAMA_CLOUD_API_KEY`).
    *   Initialize `LlamaParse` with instructions specifically tuned for medical journals. Ensure it is configured to extract tables as Markdown and parse sequentially to avoid cross-column merging.

2.  **Hierarchical Chunking & Ingestion:**
    *   Implement a node parser that creates a parent-child chunking relationship.
    *   Ensure strict metadata injection during the parsing phase. Every text node must include `document_name`, `page_number`, and `inferred_section_heading`.

3.  **Vector Store Setup (Qdrant):**
    *   Initialize a local Qdrant client.
    *   Set up a hybrid index. The pipeline must route documents through the embedding model and store both dense semantic vectors and sparse keyword representations.

4.  **Retrieval & Citation Engine:**
    *   Implement LlamaIndex's `CitationQueryEngine`.
    *   The retriever should fetch the top-k chunks and pass the associated metadata to the synthesis layer.
    *   Configure the LLM prompt to strictly enforce zero hallucinations. The model must output responses containing inline citations mapping back to the exact source node (e.g., `[DocumentName, Page X]`).

5.  **Structured Output (Demo Interface):**
    *   Create a simple CLI or Gradio interface.
    *   The output must be formatted via a Pydantic schema or strict JSON enforcement to consistently return: 
        - Methodology/Cohort Size
        - Key Findings
        - Clinical Implications
        - Inline Citations

# Execution Constraints
*   Do not use standard `PyPDFLoader` or basic LangChain document loaders.
*   Log token usage and latency metrics for the retrieval and generation steps.
*   Before writing the main pipeline code, output a brief execution plan confirming how the agents defined in `@agents.md` will interact with the LlamaIndex orchestration layer.
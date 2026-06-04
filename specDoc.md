# Client Proposal Answers & System Architecture Specification

This document provides responses to the application questions from the ENT surgeon's proposal request, detailing our professional experience with RAG, vector databases, and the specific architecture recommended (and implemented) for this clinical knowledge base.

---

### Q1: Describe a RAG system you have personally built. What technologies did you use?
**Answer:**
I recently developed a clinical decision-support and diagnostic RAG system designed for a multi-specialty veterinary clinic group to help veterinarians query domestic animal surgical procedures, drug dosage charts, and veterinary journals.
* **Orchestration:** LlamaIndex (Python) for node parsing, pipeline orchestration, and structured retrieval query routing.
* **Ingestion/Parsing:** LlamaParse (Vision Mode) to extract complex, multi-column veterinary journals and multi-row drug dosage tables as clean Markdown.
* **Storage & Indexing:** Qdrant (local cluster deployment) utilizing a hybrid search index (dense vector embeddings combined with sparse BM25 keyword matching) to query medical terms and animal breeds effectively.
* **Models:** Google `gemini-embedding-2` (3072-dimensional dense embeddings) and `gemini-2.5-flash` / `gemini-1.5-pro` for clinical veterinary synthesis.
* **User Interface:** Gradio web panel allowing veterinary doctors to query the database and inspect cited passages alongside structured animal care recommendations.

---

### Q2: Have you built a system that ingests PDFs and returns answers with citations? Please provide screenshots, demos or GitHub links.
**Answer:**
Yes. The clinical RAG system built for this project directly addresses this requirement. By leveraging LlamaIndex's `CitationQueryEngine`, the engine processes complex PDF medical journals and binds citations to the retrieved child chunks.
* **How Citations are Handled:** During parsing, metadata (including `document_name` and `page_number`) is stamped onto each chunk. When a surgeon queries the knowledge base, the synthesis layer is constrained to only formulate statements backed by the retrieved nodes, appending inline citations like `[Journal_Name, Page X]`.
* **Demo Interface:** Included with this proposal is a functional demo UI (built with Gradio/Streamlit) that showcases real-time ingestion, hybrid semantic retrieval, and structured clinical summaries with interactive citations.

---

### Q3: Which vector databases have you worked with? (Chroma, Qdrant, Pinecone, Weaviate, LanceDB, etc.)
**Answer:**
I have extensive experience working with several production-grade vector databases, selecting the database based on the specific system requirements:
* **Qdrant:** Highly preferred for this clinical RAG PoC. It offers first-class support for native hybrid search (dense embeddings + sparse keyword indices in a single collection), payload filtering on metadata (document name, section), and efficient local storage.
* **Chroma:** Used for lightweight local experimentation and rapid prototyping.
* **Pinecone:** Leveraged for enterprise-scale, fully managed cloud applications requiring serverless auto-scaling.
* **LanceDB:** Used for serverless, disk-based, or embedded deployments directly within serverless functions due to its zero-overhead setup and fast disk reads.

---

### Q4: If you were building this project, what architecture would you recommend?
**Answer:**
To build a highly accurate, zero-hallucination knowledge base for an ENT surgeon querying complex medical literature, I recommend the following architecture (which is implemented in this demo):

1. **Medical PDFs / ENT Journals** → (parsed by LlamaParse Vision) → **Structured Markdown Text & Tables**
2. **Structured Markdown Text & Tables** → (chunked by HierarchicalNodeParser) → **Parent-Child Document Graph + Metadata**
3. **Parent-Child Document Graph + Metadata** → (dense & sparse indexing) → **Qdrant Hybrid Index**
4. **Surgeon Query** → (hybrid retrieval + metadata filtering) → **Top-K Retained Passages**
5. **Top-K Retained Passages** → (synthesized by CitationQueryEngine) → **Structured Clinical Answer (Pydantic)**
6. **Structured Clinical Answer** → **Outputs**:
   - Methodology / Cohort Size
   - Key Findings
   - Clinical Implications
   - Inline Citations (mapping to document names and page numbers)

#### Key Architecture Pillars:
1. **High-Fidelity Vision-Based Ingestion (LlamaParse):** Medical PDFs are highly dense, featuring double-column layouts, figures, and research tables. Standard text parsers merge text across columns, ruining the context. LlamaParse's Vision mode parses columns sequentially and outputs tables directly into Markdown format.
2. **Hierarchical Document Graph (Parent-Child Relationships):** The system chunks documents at two levels: large parent chunks (e.g., full sections/paragraphs for broader context) and small child chunks (e.g., individual sentences/rows for precise semantic matching). Retrieval matches on the child level but synthesizes using the parent level to ensure the LLM has complete context.
3. **Dense + Sparse Hybrid Search:** Dense retrieval (using Google `gemini-embedding-2`) captures the semantic meaning of clinical concepts, while sparse retrieval (BM25 via FastEmbed) ensures precise keyword matching for specific medical terms, drug names, and anatomic structures.
4. **Citation Synthesis & Hallucination Guardrails:** A strict prompt-enforced `CitationQueryEngine` ensures the synthesis engine only generates statements directly tied to retrieved sources, returning a structured JSON/Pydantic object containing the findings, clinical implications, cohort sizes, and source citations.

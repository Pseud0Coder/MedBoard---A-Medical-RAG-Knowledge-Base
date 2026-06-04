import os
import re
from pathlib import Path
from dotenv import load_dotenv
import qdrant_client
from llama_parse import LlamaParse
from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    Settings
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.llms.gemini import Gemini
from fastembed import TextEmbedding
from pydantic import PrivateAttr
import time

class CustomLocalEmbedding(BaseEmbedding):
    _model: TextEmbedding = PrivateAttr()

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model = TextEmbedding()  # Uses BAAI/bge-small-en-v1.5 ONNX model locally

    @classmethod
    def class_name(cls) -> str:
        return "CustomLocalEmbedding"

    def _get_query_embedding(self, query: str) -> list[float]:
        embeddings = list(self._model.embed([query]))
        return [float(x) for x in embeddings[0]]

    def _get_text_embedding(self, text: str) -> list[float]:
        embeddings = list(self._model.embed([text]))
        return [float(x) for x in embeddings[0]]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        embeddings = list(self._model.embed(texts))
        return [[float(x) for x in e] for e in embeddings]

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embedding(text)

# Load env variables
load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=True)
if not os.getenv("GOOGLE_GENERATIVE_AI_API_KEY"):
    load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)

# Setup settings
gemini_api_key = os.getenv("GOOGLE_GENERATIVE_AI_API_KEY") or os.getenv("GOOGLE_API_KEY")
Settings.llm = Gemini(model="models/gemini-2.5-flash", api_key=gemini_api_key)
Settings.embed_model = CustomLocalEmbedding()

DB_PATH = "./qdrant_db"
COLLECTION_NAME = "medical_kb"

def infer_headings(markdown_text):
    """
    Parses markdown text to construct a mapping of character offsets to active headings.
    Allows child chunks to locate their surrounding section heading.
    """
    headings = []
    # Find all markdown headings like # H1, ## H2, etc.
    pattern = re.compile(r'^(#{1,6})\s+(.+)$', re.MULTILINE)
    for match in pattern.finditer(markdown_text):
        headings.append({
            'start': match.start(),
            'level': len(match.group(1)),
            'title': match.group(2).strip()
        })
    return headings

def get_inferred_heading(node_text, full_doc_text, headings):
    """
    Determines the current section heading of a chunk by finding its position in the document.
    """
    if not headings:
        return "Introduction/General"
    
    idx = full_doc_text.find(node_text)
    if idx == -1:
        # Fallback: scan node text itself for any heading
        own_headings = re.findall(r'^(?:#{1,6})\s+(.+)$', node_text, re.MULTILINE)
        return own_headings[0] if own_headings else "General Content"
    
    # Find the closest heading that starts before this node text index
    active_heading = "Introduction/General"
    for heading in headings:
        if heading['start'] <= idx:
            active_heading = heading['title']
        else:
            break
            
    # Clean up markdown styling from title
    active_heading = re.sub(r'[*_`]', '', active_heading)
    return active_heading

def parse_and_index_pdfs(data_dir="./data"):
    # Ensure directories exist
    data_path = Path(data_dir)
    data_path.mkdir(exist_ok=True)
    
    # Initialize LlamaParse
    llama_parse_api_key = os.getenv("LLAMA_CLOUD_API_KEY")
    gemini_api_key = os.getenv("GOOGLE_GENERATIVE_AI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    
    if not llama_parse_api_key or not gemini_api_key:
        print("WARNING: LLAMA_CLOUD_API_KEY or GOOGLE_GENERATIVE_AI_API_KEY not found in env. Ingestion will run in simulation mode.")
        # Ensure database directory exists
        os.makedirs(DB_PATH, exist_ok=True)
        return None
        
    parser = LlamaParse(
        api_key=llama_parse_api_key,
        result_type="markdown",
        verbose=True,
        language="en",
        parsing_instructions=(
            "This is a high-density peer-reviewed medical journal article. "
            "Please parse it sequentially, ensuring multi-column text flows logically rather "
            "than merging text across columns. Render all tables and charts in clear Markdown table formatting."
        )
    )
    
    # Ingest using SimpleDirectoryReader
    print(f"Reading PDFs from '{data_dir}'...")
    reader = SimpleDirectoryReader(
        input_dir=data_dir,
        required_exts=[".pdf"],
        file_extractor={".pdf": parser}
    )
    
    documents = reader.load_data()
    if not documents:
        print("No PDF documents found in data directory.")
        return None
        
    # Inject correct page numbers (1-indexed) based on order of load
    doc_page_counters = {}
    for doc in documents:
        f_name = doc.metadata.get("file_name")
        if f_name not in doc_page_counters:
            doc_page_counters[f_name] = 1
        else:
            doc_page_counters[f_name] += 1
            
        doc.metadata["page_number"] = doc_page_counters[f_name]
        doc.metadata["page_label"] = str(doc_page_counters[f_name])
        
    # Build complete document text map for heading extraction
    doc_maps = {}
    for doc in documents:
        file_name = doc.metadata.get("file_name", "unknown_doc")
        if file_name not in doc_maps:
            doc_maps[file_name] = {"text": "", "headings": []}
        doc_maps[file_name]["text"] += doc.text + "\n"
        
    for file_name in doc_maps:
        doc_maps[file_name]["headings"] = infer_headings(doc_maps[file_name]["text"])
        
    # Set up SentenceSplitter (1024 chunk size) to generate fewer nodes and avoid rate limits
    node_parser = SentenceSplitter(
        chunk_size=1024,
        chunk_overlap=50
    )
    
    print("Parsing documents into chunks...")
    nodes = node_parser.get_nodes_from_documents(documents)
    
    # Ingest metadata strictly
    print("Enriching metadata...")
    for node in nodes:
        node_text = node.text
        doc_name = node.metadata.get("file_name", "unknown_doc")
        # Clean up doc name extension for clean citations
        doc_name = Path(doc_name).stem
        
        # Inject standard metadata
        node.metadata["document_name"] = doc_name
        # Page numbers can be string or int, handle appropriately
        page_num = node.metadata.get("page_label", "1")
        node.metadata["page_number"] = str(page_num)
        
        # Infer section headings
        doc_info = doc_maps.get(node.metadata.get("file_name", ""), None)
        if doc_info:
            node.metadata["inferred_section_heading"] = get_inferred_heading(
                node_text, doc_info["text"], doc_info["headings"]
            )
        else:
            node.metadata["inferred_section_heading"] = "General Content"

    # Set up Qdrant Vector Store
    print(f"Initializing Qdrant storage at '{DB_PATH}'...")
    client = qdrant_client.QdrantClient(path=DB_PATH)
    
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        enable_hybrid=True # Enable hybrid Dense + Sparse search
    )
    
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    # Ingest only leaf nodes (children) into vector database to ensure high-fidelity granular matches,
    # LlamaIndex will map child-to-parent when retrieved if configured.
    # Alternatively, index all nodes. Indexing all nodes lets the retriever find both.
    print("Indexing nodes...")
    storage_context.docstore.add_documents(nodes)
    index = VectorStoreIndex(
        nodes=nodes,
        storage_context=storage_context
    )
    
    print("Ingestion completed successfully!")
    client.close()
    return index

if __name__ == "__main__":
    # Create sample data dir and run
    os.makedirs("./data", exist_ok=True)
    parse_and_index_pdfs()

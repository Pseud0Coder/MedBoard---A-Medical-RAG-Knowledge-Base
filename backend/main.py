import os
import shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Import local modules
from ingest import parse_and_index_pdfs
from query import query_clinical_kb

from fastapi import FastAPI, UploadFile, File, HTTPException, Form

app = FastAPI(title="MedBoard Knowledge Query API")

# Setup CORS to allow Svelte frontend on port 5173
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For dev environment
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

class QueryPayload(BaseModel):
    query: str
    mode: str = "general" # 'general' or 'report'
    history: list = []
    service: str = "google"
    apiKey: str = None
    llamaKey: str = None
    customInstructions: str = None

@app.get("/api/documents")
def get_documents():
    """Lists PDF documents currently stored in the backend database directory."""
    try:
        files = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]
        return {"documents": files}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...), llamaKey: str = Form(None)):
    """Handles parsing and ingestion of uploaded PDF document."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
        
    destination = DATA_DIR / file.filename
    try:
        with destination.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Run actual ingestion
        index = parse_and_index_pdfs(data_dir=str(DATA_DIR), llama_key=llamaKey)
        
        status = "indexed" if index else "bypassed (simulation mode)"
        return {
            "status": "success",
            "message": f"Successfully processed and {status} '{file.filename}'.",
            "filename": file.filename
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

@app.delete("/api/documents/{filename}")
def delete_document(filename: str):
    """Deletes a document from the local directory and removes its vectors from Qdrant."""
    file_path = DATA_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found in local directory.")
        
    try:
        # 1. Delete physical PDF file
        file_path.unlink()
        
        # 2. Delete points from local Qdrant collection if database exists
        import qdrant_client
        from qdrant_client.http import models
        
        DB_PATH = "./qdrant_db"
        COLLECTION_NAME = "medical_kb"
        doc_stem = Path(filename).stem
        
        if os.path.exists(DB_PATH):
            client = qdrant_client.QdrantClient(path=DB_PATH)
            client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="metadata.document_name",
                                match=models.MatchValue(value=doc_stem)
                            )
                        ]
                    )
                )
            )
            client.close()
            
        return {"status": "success", "message": f"Successfully deleted '{filename}' from catalog and indexes."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")

@app.post("/api/query")
def run_query(payload: QueryPayload):
    """Executes RAG synthesis in selected mode (general/report)."""
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query string cannot be empty.")
    
    try:
        result = query_clinical_kb(
            payload.query, 
            mode=payload.mode, 
            history=payload.history,
            service=payload.service,
            api_key=payload.apiKey,
            llama_key=payload.llamaKey,
            custom_instructions=payload.customInstructions
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

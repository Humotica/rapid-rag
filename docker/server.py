"""
RapidRAG Docker API Server
==========================

Local RAG as a service - semantic search and LLM queries.

Endpoints:
- POST /add - Add text to collection
- POST /add_file - Add file (multipart upload)
- POST /search - Semantic search
- POST /query - RAG query with LLM answer
- GET /collections - List collections
- GET /info/{collection} - Collection info
- DELETE /{collection} - Clear collection
- GET /health - Health check
"""

import os
from pathlib import Path
from typing import Optional, List
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rapid_rag import RapidRAG

# Configuration
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_COLLECTION = os.environ.get("DEFAULT_COLLECTION", "default")
PERSIST_DIR = os.environ.get("PERSIST_DIR", "/data")

# FastAPI app
app = FastAPI(
    title="RapidRAG API",
    description="Fast local RAG - semantic search and LLM queries",
    version="0.2.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# RAG instances cache
_rag_cache = {}


def get_rag(collection: str = None) -> RapidRAG:
    """Get or create RapidRAG instance."""
    collection = collection or DEFAULT_COLLECTION
    if collection not in _rag_cache:
        persist_path = f"{PERSIST_DIR}/{collection}"
        _rag_cache[collection] = RapidRAG(
            collection_name=collection,
            persist_dir=persist_path,
            ollama_url=OLLAMA_URL
        )
    return _rag_cache[collection]


# Request/Response models
class AddTextRequest(BaseModel):
    text: str
    doc_id: Optional[str] = None
    collection: Optional[str] = None
    metadata: Optional[dict] = None


class AddResponse(BaseModel):
    doc_id: str
    collection: str
    total_docs: int


class SearchRequest(BaseModel):
    query: str
    collection: Optional[str] = None
    num_results: int = 5


class SearchResult(BaseModel):
    id: str
    content: str
    score: float
    metadata: dict


class SearchResponse(BaseModel):
    results: List[SearchResult]
    query: str
    collection: str


class QueryRequest(BaseModel):
    question: str
    collection: Optional[str] = None
    model: str = "qwen2.5:7b"
    num_context: int = 5


class QueryResponse(BaseModel):
    answer: str
    sources: List[SearchResult]
    question: str
    model: str


# Endpoints
@app.get("/health")
async def health():
    """Health check."""
    return {
        "status": "healthy",
        "persist_dir": PERSIST_DIR,
        "ollama_url": OLLAMA_URL,
        "default_collection": DEFAULT_COLLECTION
    }


@app.get("/")
async def root():
    """Welcome endpoint."""
    return {
        "service": "RapidRAG API",
        "version": "0.2.0",
        "description": "Fast local RAG - semantic search and LLM queries",
        "endpoints": {
            "add": "POST /add - Add text to collection",
            "add_file": "POST /add_file - Upload file",
            "search": "POST /search - Semantic search",
            "query": "POST /query - RAG query with LLM",
            "collections": "GET /collections - List collections",
            "info": "GET /info/{collection} - Collection info",
            "clear": "DELETE /{collection} - Clear collection",
            "docs": "GET /docs - API documentation"
        }
    }


@app.post("/add", response_model=AddResponse)
async def add_text(request: AddTextRequest):
    """Add text to collection."""
    try:
        rag = get_rag(request.collection)

        metadata = request.metadata or {}
        metadata["source"] = "api_upload"

        if request.doc_id:
            rag.add(request.doc_id, request.text, metadata=metadata)
            doc_id = request.doc_id
        else:
            doc_id = rag._generate_id(request.text)
            rag.add(doc_id, request.text, metadata=metadata)

        return AddResponse(
            doc_id=doc_id,
            collection=request.collection or DEFAULT_COLLECTION,
            total_docs=rag.count()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/add_file")
async def add_file(
    file: UploadFile = File(...),
    collection: Optional[str] = Form(None),
    chunk_size: int = Form(1000),
    chunk_overlap: int = Form(200)
):
    """Upload and add a file to collection."""
    try:
        rag = get_rag(collection)

        # Save to temp file
        temp_path = Path(f"/tmp/{file.filename}")
        content = await file.read()
        temp_path.write_bytes(content)

        # Add to collection
        ids = rag.add_file(temp_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        # Cleanup
        temp_path.unlink()

        return {
            "filename": file.filename,
            "chunks": len(ids),
            "chunk_ids": ids,
            "collection": collection or DEFAULT_COLLECTION,
            "total_docs": rag.count()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """Semantic search in collection."""
    try:
        rag = get_rag(request.collection)

        if rag.count() == 0:
            return SearchResponse(
                results=[],
                query=request.query,
                collection=request.collection or DEFAULT_COLLECTION
            )

        results = rag.search(request.query, n_results=request.num_results)

        return SearchResponse(
            results=[
                SearchResult(
                    id=r["id"],
                    content=r["content"],
                    score=r["score"],
                    metadata=r["metadata"]
                )
                for r in results
            ],
            query=request.query,
            collection=request.collection or DEFAULT_COLLECTION
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """RAG query with LLM answer."""
    try:
        rag = get_rag(request.collection)

        if rag.count() == 0:
            raise HTTPException(
                status_code=400,
                detail=f"Collection '{request.collection or DEFAULT_COLLECTION}' is empty"
            )

        result = rag.query(
            request.question,
            n_results=request.num_context,
            model=request.model
        )

        return QueryResponse(
            answer=result["answer"],
            sources=[
                SearchResult(
                    id=s["id"],
                    content=s["content"][:500],  # Truncate for response
                    score=s["score"],
                    metadata=s["metadata"]
                )
                for s in result["sources"]
            ],
            question=request.question,
            model=request.model
        )
    except HTTPException:
        raise
    except Exception as e:
        if "Connection refused" in str(e):
            raise HTTPException(status_code=503, detail="Ollama not available")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/collections")
async def list_collections():
    """List all collections."""
    persist_path = Path(PERSIST_DIR)

    if not persist_path.exists():
        return {"collections": [], "persist_dir": PERSIST_DIR}

    collections = []
    for item in persist_path.iterdir():
        if item.is_dir():
            try:
                rag = get_rag(item.name)
                collections.append({
                    "name": item.name,
                    "docs": rag.count(),
                    "path": str(item)
                })
            except:
                collections.append({
                    "name": item.name,
                    "docs": "?",
                    "path": str(item)
                })

    return {
        "collections": collections,
        "persist_dir": PERSIST_DIR,
        "total": len(collections)
    }


@app.get("/info/{collection}")
async def collection_info(collection: str):
    """Get collection info."""
    try:
        rag = get_rag(collection)
        return {
            "collection": collection,
            "docs": rag.count(),
            "persist_dir": rag.persist_dir,
            "embedding_model": rag.embedding_model,
            "ollama_url": rag.ollama_url
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/{collection}")
async def clear_collection(collection: str, confirm: bool = False):
    """Clear a collection."""
    if not confirm:
        raise HTTPException(
            status_code=400,
            detail="Set confirm=true to clear collection"
        )

    try:
        rag = get_rag(collection)
        count_before = rag.count()
        rag.clear()

        # Remove from cache
        if collection in _rag_cache:
            del _rag_cache[collection]

        return {
            "cleared": collection,
            "docs_removed": count_before
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)

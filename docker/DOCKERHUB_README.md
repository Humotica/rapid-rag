# RapidRAG - Local RAG as a Service

> Fast local RAG with semantic search and LLM queries. No cloud, no API keys, just your data.

## Quick Start

```bash
# Run with external Ollama
docker run -v ./data:/data -p 8000:8000 \
  -e OLLAMA_URL=http://host.docker.internal:11434 \
  jtmeent/rapid-rag

# Test it
curl localhost:8000/health
```

## Features

- **Semantic Search**: Powered by sentence-transformers embeddings
- **Local LLM**: Uses Ollama for RAG queries - no API keys needed
- **Persistent Storage**: Vector database persists to mounted volume
- **File Upload**: Add PDFs, text files, markdown to your collection
- **Multi-Collection**: Organize documents in separate collections
- **Zero Config**: Works out of the box with sensible defaults

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/add` | POST | Add text to collection |
| `/add_file` | POST | Upload file (multipart) |
| `/search` | POST | Semantic search |
| `/query` | POST | RAG query with LLM answer |
| `/collections` | GET | List all collections |
| `/info/{collection}` | GET | Collection info |
| `/{collection}` | DELETE | Clear collection |
| `/health` | GET | Health check |
| `/docs` | GET | Swagger API docs |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama API URL |
| `DEFAULT_COLLECTION` | `default` | Default collection name |
| `PERSIST_DIR` | `/data` | Data persistence directory |
| `PORT` | `8000` | Server port |

## Usage Examples

### Add Text
```bash
curl -X POST localhost:8000/add \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Python is a programming language created by Guido van Rossum.",
    "doc_id": "python-intro"
  }'
```

### Upload a File
```bash
curl -X POST localhost:8000/add_file \
  -F "file=@document.pdf" \
  -F "collection=my-docs"
```

### Semantic Search
```bash
curl -X POST localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Who created Python?", "num_results": 3}'
```

### RAG Query (with LLM)
```bash
curl -X POST localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is Python and who made it?",
    "model": "qwen2.5:7b"
  }'
```

## With Docker Compose

```yaml
version: '3.8'
services:
  ollama:
    image: ollama/ollama
    volumes:
      - ollama_data:/root/.ollama

  rapid-rag:
    image: jtmeent/rapid-rag
    ports:
      - "8000:8000"
    volumes:
      - ./data:/data
    environment:
      - OLLAMA_URL=http://ollama:11434
    depends_on:
      - ollama

volumes:
  ollama_data:
```

## Links

- [PyPI Package](https://pypi.org/project/rapid-rag/)
- [Humotica](https://humotica.com)
- [Source Code](https://github.com/humotica/rapid-rag)

## Part of Humotica Stack

RapidRAG is part of the Humotica AI stack with 40K+ downloads:
- tibet-audit, tibet-forge, tibet-core
- oomllama, ainternet, sensory
- And many more MCP servers!

---
Made with love by Humotica

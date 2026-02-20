# Contributing to rapid-rag

Fast local RAG for everyone. Contributions welcome!

## How to Contribute

1. **Fork** this repository
2. **Clone** your fork locally
3. **Create a branch** for your changes
4. **Make your changes**
5. **Test** your changes
6. **Submit a Pull Request**

## Development Setup

```bash
git clone https://github.com/YOUR_USERNAME/rapid-rag.git
cd rapid-rag
pip install -e ".[dev]"
pytest
```

## What We Need Help With

### Features
- More file formats (.docx, .html, .json)
- Additional embedding models
- Query rewriting / expansion
- Multi-collection search
- Streaming responses

### Integrations
- More LLM backends (vLLM, llama.cpp direct)
- Vector DB alternatives (Qdrant, Milvus)
- Cloud storage sources

### Documentation
- Usage examples
- Performance benchmarks
- Deployment guides

## TIBET Integration

rapid-rag has built-in TIBET provenance. When adding features, consider:
- Does this action need an audit token?
- What's the ERIN (content)?
- What's the ERACHTER (intent)?

See [tibet-core](https://github.com/Humotica/tibet-core) for details.

## Code Style

- Python: Follow PEP 8
- Keep dependencies minimal
- Document public functions
- Add type hints

## Questions?

Open an issue! Or reach out: info@humotica.com

## License

MIT - Humotica

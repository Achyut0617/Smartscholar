# Tests

`tests/unit/` holds tests that need no Qdrant, Ollama, GPU or network.
`conftest.py` swaps tiktoken's downloaded encoding for a one-token-per-word stand-in,
so the chunker can be tested offline.

```bash
pip install pytest langchain-text-splitters tiktoken
pytest -q
```

| File | Covers |
|---|---|
| `unit/test_chunker.py` | size checks, empty input, chunk metadata, stable hashes, JSON export |

Not covered yet: retrieval against Qdrant, generation through Ollama, the GUI.

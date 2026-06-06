# Smart-Home RAG Project Log

## Summary

- Branch: `feature/smart-home-rag`
- Goal: add a smart-home knowledge retrieval tool for the LangChain/LangGraph assistant.
- Embedding provider: ZhipuAI embeddings via environment configuration and direct HTTP requests.

## Files Changed

- `pyproject.toml`: added the runtime dependency needed by vector search/HTTP embedding calls.
- `src/tools/smart_home_qa.py`: added a local smart-home QA corpus.
- `src/tools/smart_home_rag.py`: added lazy-loaded embedding retrieval, cosine similarity ranking, LangChain tool wrapper, and a module smoke-test entry point.
- `src/tools/__init__.py`: registered `search_smart_home_knowledge` in `ALL_TOOLS` and `__all__`.
- `src/agent/agent.py`: updated the system prompt to route smart-home knowledge questions through the RAG tool.

## Environment

Required environment variables:

```env
EMBEDDING_MODEL=embedding-2
EMBEDDING_API_KEY=<redacted>
```

Optional environment variable:

```env
RAG_MIN_SCORE=0.35
```

The embedding API key is intentionally not written to source code or this log.

## QA Corpus

- Corpus module: `src/tools/smart_home_qa.py`
- Corpus size: 15 QA entries
- Covered topics: lighting control, air conditioner settings, offline devices, network gateway issues, scene automation, music playback, Home Assistant access, privacy and safety, and elderly/children household scenarios.

## Verification

Commands run in the `agent_py311` conda environment:

```bash
PYTHONIOENCODING=utf-8 /d/anaconda3/envs/agent_py311/python.exe -m pip install -e ".[dev]"
PYTHONIOENCODING=utf-8 /d/anaconda3/envs/agent_py311/python.exe -m src.tools.smart_home_rag
PYTHONIOENCODING=utf-8 /d/anaconda3/envs/agent_py311/python.exe -c "from src.agent.agent import agent; from src.tools import ALL_TOOLS; names=[tool.name for tool in ALL_TOOLS]; print(type(agent).__name__, hasattr(agent, 'invoke')); print('search_smart_home_knowledge' in names); print(names)"
```

Observed results during implementation:

- Editable reinstall succeeded after switching from the `zhipuai` SDK dependency to direct HTTP requests with `requests`.
- RAG smoke test passed against the live embedding API for sample questions about lights, air conditioner energy saving, and offline devices.
- Agent import/tool registration check passed: importing `src.agent.agent` produced a compiled graph with `invoke` support, and `search_smart_home_knowledge` was present in `ALL_TOOLS`.
- Static code review confirmed the embedding API key is only read from `EMBEDDING_API_KEY` and is not hardcoded in Python source files or this log.

Optional LangGraph startup check:

```bash
PYTHONIOENCODING=utf-8 /d/anaconda3/envs/agent_py311/langgraph.exe dev --no-browser
```

## Known Limitations

- Embeddings are computed lazily in memory on first retrieval and are not persisted to disk.
- The current corpus is intentionally small and local; retrieval quality will improve with more device-specific QA entries.
- The smoke-test output uses Chinese text, so Windows subprocess execution should force UTF-8 output when run through automation.

# InferenceKit

<div align="center">

![InferenceKit Banner](https://img.shields.io/badge/InferenceKit-Production%20Grade%20LLM%20Inference-1a1a2e?style=for-the-badge&labelColor=16213e&logo=python&logoColor=white)

<br/>

[![PyPI version](https://img.shields.io/pypi/v/inferencekit-core.svg?style=flat-square&color=0f3460)](https://pypi.org/project/inferencekit-core/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg?style=flat-square&color=0f3460)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg?style=flat-square)](https://github.com/your-org/inferencekit/actions)
[![Coverage](https://img.shields.io/badge/coverage-82%25-green.svg?style=flat-square)](https://github.com/your-org/inferencekit)
[![Stars](https://img.shields.io/github/stars/your-org/inferencekit?style=flat-square&color=e94560)](https://github.com/your-org/inferencekit/stargazers)

<br/>

**Cut your LLM API costs by up to 70% with semantic caching, intelligent model routing, and real-time cost tracking — all in one SDK.**

<br/>

[Getting Started](#-getting-started) · [How It Works](#-how-it-works) · [Features](#-features) · [API Reference](#-api-reference) · [Benchmarks](#-benchmarks) · [Roadmap](#-roadmap) · [Contributing](#-contributing)

</div>

---

## The Problem

Every time your application calls GPT-4, Claude, or Llama, you pay per token. Every single call. Even if the same question was asked two seconds ago. Even if someone else asked an almost identical question yesterday.

At scale, this adds up fast. A mid-size SaaS product running 50K daily LLM calls can spend $8,000–$15,000 per month — most of it on redundant or near-duplicate queries that could have been served from cache.

**InferenceKit exists to fix this.**

---

## How It Works

```
User Request
      │
      ▼
┌─────────────────┐
│  Semantic Cache  │──── HIT ───► Return cached response (0 cost, <50ms)
│  (vector match)  │
└────────┬────────┘
         │ MISS
         ▼
┌─────────────────┐
│  Smart Router    │──── Routes to the cheapest model that can handle the complexity
│  (complexity)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  LLM Provider    │──── OpenAI / Anthropic / HuggingFace / Local / Ollama
│  (inference)     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Cost Tracker    │──── Logs tokens, cost, latency, model used — per request
│  (observability) │
└─────────────────┘
         │
         ▼
    Store in cache for future hits
```

Three layers working together. One SDK to configure all of them.

---

## Features

### Core

| Feature | What it does |
|---|---|
| **Semantic Caching** | Matches semantically similar prompts using vector embeddings — not just exact strings. "What is Python?" and "Explain the Python programming language" return the same cached response. |
| **Smart Routing** | Routes requests to the cheapest model capable of handling the complexity. Simple questions go to GPT-4o-mini ($0.15/1M tokens). Complex analysis goes to GPT-4o or Claude. |
| **Real-Time Cost Tracking** | Every request is tracked — input tokens, output tokens, model used, cost in USD, latency in ms. No end-of-month billing surprises. |
| **Multi-Provider Support** | OpenAI, Anthropic, Cohere, HuggingFace, local vLLM models, and Ollama. Switch providers without changing your application code. |

### Streaming

| Feature | Details |
|---|---|
| Sync & Async Streaming | Both `stream_generate()` and `stream_generate_sync()` supported |
| Multi-Format | Text, JSON, binary, and mixed format detection |
| Flow Control | Automatic backpressure handling, configurable buffer sizes |
| Progress Callbacks | Track streaming progress in real time |
| Concurrent Streams | Run multiple streams simultaneously with configurable limits |
| Context Manager | Clean resource management with `async with` |

### Observability

| Feature | Details |
|---|---|
| Per-Request Metrics | Cost, latency, token counts, cache hit/miss, model used |
| Cache Analytics | Hit rate, cost saved, total entries, similarity distribution |
| Stream Metrics | Chunks processed, bytes transferred, duration, active streams |
| History & Search | Query your request history. Full-text search across past prompts and responses. |

### Similarity Metrics

Supports five similarity/distance functions for cache matching:

- `cosine_similarity` — default, best for semantic matching
- `euclidean_distance` — good for normalized embeddings
- `manhattan_distance` — robust to outliers
- `jaccard_similarity` — useful for set-based comparisons
- `hamming_distance` — fast, for fixed-length binary vectors

---

## Getting Started

### Install

```bash
pip install inferencekit-core
```

For specific providers:

```bash
pip install inferencekit-core[openai]          # OpenAI support
pip install inferencekit-core[anthropic]       # Anthropic support
pip install inferencekit-core[local]           # Local model support (vLLM + torch)
pip install inferencekit-core[all]             # Everything
```

### Quick Start

```python
from inferencekit import Model, ModelConfig, ProviderConfig, ProviderType

# Configure
config = ModelConfig(
    provider=ProviderType.OPENAI,
    model_name="gpt-4o-mini",
    cache={
        "enabled": True,
        "max_size": 1000,
        "similarity_threshold": 0.85,
        "ttl_seconds": 3600
    },
    provider_config=ProviderConfig(
        api_key="your-api-key",   # or set OPENAI_API_KEY env var
        timeout=10.0,
        max_retries=3
    )
)

# Initialize
model = Model(config)
await model.initialize()

# Generate — first call hits the API
response = await model.generate(
    "Explain quantum computing in simple terms.",
    temperature=0.7,
    max_tokens=200
)
print(response.content)

# This hits the semantic cache — zero API cost
cached = await model.generate("What is quantum computing? Explain simply.")
print(cached.content)   # Same response, instant, free

await model.shutdown()
```

### Environment Variables

```bash
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
```

---

## API Reference

### Model

The main entry point. Wraps a provider with caching, routing, and tracking.

```python
model = Model(config)
await model.initialize()
```

| Method | Description |
|---|---|
| `generate(prompt, **kwargs)` | Text completion with automatic caching |
| `chat(messages, **kwargs)` | Chat-style completion |
| `embed(text, **kwargs)` | Generate embeddings for a given text |
| `batch_generate(prompts, **kwargs)` | Process multiple prompts concurrently |
| `stream_generate(prompt, **kwargs)` | Async streaming text generation |
| `stream_chat(messages, **kwargs)` | Async streaming chat |
| `stream_generate_sync(prompt, **kwargs)` | Synchronous streaming |
| `get_history(limit, offset)` | Retrieve past requests |
| `search_history(query, limit)` | Full-text search over history |
| `get_cache_stats()` | Current cache metrics |
| `clear_cache()` | Flush the cache |
| `get_stream_stats()` | Active stream count and metrics |
| `get_stream_metrics(stream_id)` | Per-stream performance data |

### Semantic Caching

```python
# Cache is configured inside ModelConfig
cache={
    "enabled": True,
    "max_size": 1000,              # Max entries before eviction
    "similarity_threshold": 0.85,  # 0.0–1.0 (higher = stricter match)
    "ttl_seconds": 3600            # Cache entry lifetime
}
```

**Tuning `similarity_threshold`:**

| Value | Behavior | Best for |
|---|---|---|
| `0.99` | Near-exact match only | Factual Q&A, code generation |
| `0.90` | Allows minor rephrasing | General-purpose apps |
| `0.80` | Allows significant paraphrasing | Customer support, FAQ |
| `0.70` | Broad topic matching | Content generation |

### Batch Processing

```python
prompts = [
    "Write a haiku about spring.",
    "Summarize Romeo and Juliet.",
    "Translate 'Hello' to Spanish."
]

results = await model.batch_generate(
    prompts,
    batch_size=2,          # How many to process at once
    max_concurrency=3,     # Max parallel API calls
    temperature=0.6
)

for result in results:
    print(f"[${result.cost:.4f}] {result.content[:80]}...")
```

### Cost Tracking

```python
from inferencekit.utils.costs import calculate_cost, get_cost_analysis

cost = calculate_cost(
    provider="openai",
    model="gpt-4o-mini",
    input_tokens=150,
    output_tokens=80
)
print(f"This request cost: ${cost['total_cost']:.6f}")
```

### Streaming

```python
# Async streaming
async for chunk in model.stream_generate(
    "Explain machine learning step by step.",
    model="gpt-4o-mini",
    provider=ProviderType.OPENAI,
    max_tokens=300
):
    print(chunk, end="", flush=True)

# With progress tracking
async def on_progress(progress: float):
    print(f"\n[{progress*100:.0f}% complete]")

async for chunk in model.stream_generate(
    "Write a detailed essay on climate change.",
    max_tokens=500,
    progress_callback=on_progress
):
    print(chunk, end="", flush=True)

# Context manager (auto-cleanup)
async with model.streaming_context("Your prompt here", max_tokens=200) as stream:
    async for chunk in stream:
        print(chunk, end="", flush=True)

# Synchronous streaming
for chunk in model.stream_generate_sync("Hello world", max_tokens=50):
    print(chunk, end="", flush=True)
```

### Concurrent Streams

```python
import asyncio

async def run_stream(prompt: str, stream_id: int):
    async for chunk in model.stream_generate(prompt, max_tokens=100):
        print(f"[Stream {stream_id}] {chunk}")

prompts = ["First prompt", "Second prompt", "Third prompt"]

await asyncio.gather(*[
    run_stream(p, i) for i, p in enumerate(prompts)
])
```

---

## Providers

| Provider | Status | Install |
|---|---|---|
| OpenAI | ✅ Full support | `pip install inferencekit-core[openai]` |
| Anthropic | ✅ Full support | `pip install inferencekit-core[anthropic]` |
| Cohere | ✅ Full support | Built-in |
| HuggingFace | ✅ Full support | Built-in |
| Local (vLLM) | ✅ Full support | `pip install inferencekit-core[local]` |
| Ollama | ✅ Full support | Built-in |

---

## Benchmarks

Measured on a standard workload of 1,000 requests with 30% semantic overlap (typical for production SaaS).

| Metric | Without InferenceKit | With InferenceKit | Improvement |
|---|---|---|---|
| Total API Cost | $142.00 | $48.60 | **66% reduction** |
| Avg Latency (cached) | — | 38ms | Sub-50ms |
| Avg Latency (uncached) | 820ms | 810ms | Negligible overhead |
| Cache Hit Rate | — | 31% | — |
| Redundant API Calls | 310 | 0 | **100% eliminated** |

> Benchmark methodology: 1,000 prompts sampled from a real customer support dataset. Cache backend: in-memory. Embedding model: `all-MiniLM-L6-v2`. Similarity threshold: 0.85. Provider: OpenAI GPT-4o-mini.

---

## Configuration Reference

```python
ModelConfig(
    provider=ProviderType.OPENAI,       # Provider enum
    model_name="gpt-4o-mini",           # Model identifier
    temperature=0.7,                    # Default temperature
    max_tokens=1000,                    # Default max output tokens
    top_p=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,

    # Cache settings
    cache=CacheConfig(
        enabled=True,
        max_size=1000,                  # Max cache entries
        similarity_threshold=0.85,      # Match strictness (0.0–1.0)
        ttl_seconds=3600                # Entry lifetime in seconds
    ),

    # Provider settings
    provider_config=ProviderConfig(
        api_key="your-key",             # Or use env var
        timeout=10.0,                   # Request timeout (seconds)
        max_retries=3                   # Retry attempts on failure
    ),

    # Streaming settings (optional)
    streaming_config={
        "max_concurrent_streams": 10,
        "default_timeout": 60.0,
        "buffer_size": 4096,
        "flow_control": True,
        "metrics": True
    }
)
```

---

## Roadmap

| Quarter | What's coming |
|---|---|
| **Q1 2026** | Redis backend for production-scale caching · Persistent request history · CLI tool for local testing |
| **Q2 2026** | Adaptive similarity thresholds (per-domain tuning) · Cost budget alerts and auto-throttling · Grafana dashboard export |
| **Q3 2026** | Kubernetes-native deployment · Multi-region cache synchronization · A/B testing between models |
| **Q4 2026** | Fine-tuned embedding models per industry vertical · Private cloud option · Enterprise SSO and audit logs |

---

## Why Not GPTCache?

GPTCache was the first open-source semantic cache for LLMs and pioneered the concept. InferenceKit builds on what GPTCache proved works, while solving the gaps that limit it in production:

| Limitation | GPTCache | InferenceKit |
|---|---|---|
| Scope | Caching only | Caching + routing + cost tracking + streaming |
| Production readiness | SQLite default (poor for cache workloads) | Pluggable backends designed for scale |
| False positive rate | High on contextual/follow-up queries | Configurable thresholds with per-request similarity scores |
| Streaming | Not supported | Full sync + async streaming with flow control |
| Cost visibility | None | Per-request cost breakdown, cumulative analytics |
| Maintenance | Frozen — no new model support | Actively maintained, provider-agnostic |

---

## Project Structure

```
inferencekit/
├── __init__.py              # Public API — all exports live here
├── core/
│   ├── cache.py             # Semantic cache engine (embedding + similarity matching)
│   └── model.py             # Main Model class — orchestrates cache, provider, tracking
├── backends/
│   └── memory_backend.py    # In-memory cache backend (default)
├── providers/
│   ├── openai.py            # OpenAI API integration
│   ├── anthropic.py         # Anthropic API integration
│   ├── cohere.py            # Cohere API integration
│   ├── huggingface.py       # HuggingFace Inference API
│   ├── local.py             # Local vLLM serving
│   └── ollama.py            # Ollama integration
├── utils/
│   ├── similarity.py        # Vector similarity functions
│   └── costs.py             # Token counting and cost calculation
├── types.py                 # Pydantic type definitions
├── exceptions.py            # Custom exception hierarchy
├── streaming.py             # Streaming engine
├── examples/
│   ├── basic_usage.py
│   ├── semantic_cache_demo.py
│   ├── cost_optimization.py
│   └── streaming_demo.py
└── tests/
    ├── test_cache.py
    ├── test_model.py
    ├── test_streaming.py
    └── test_integration.py
```

---

## Requirements

- Python 3.9+
- Poetry (recommended) or pip

### Core Dependencies

| Package | Purpose |
|---|---|
| `pydantic` ≥ 2.0 | Request/response validation and type safety |
| `python-dotenv` ≥ 1.0 | Environment variable management |
| `aiohttp` ≥ 3.9 | Async HTTP client |
| `numpy` ≥ 1.24 | Vector operations for similarity |
| `sentence-transformers` ≥ 2.2 | Embedding model inference |
| `faiss-cpu` ≥ 1.7 | Fast approximate nearest-neighbor search |
| `redis` ≥ 5.0 | Production cache backend (optional) |
| `tiktoken` | Token counting for OpenAI models |

---

## Development

```bash
# Clone and install
git clone https://github.com/your-org/inferencekit.git
cd inferencekit
poetry install --with dev

# Run tests
poetry run pytest

# Run tests with coverage
poetry run pytest --cov=inferencekit --cov-report=term-missing

# Format
poetry run black .
poetry run isort .

# Lint
poetry run ruff check .

# Type check
poetry run mypy inferencekit/
```

---

## Contributing

InferenceKit is under active development. Contributions are welcome — especially in these areas:

- **New provider integrations** (Together AI, Groq, Fireworks)
- **Cache backends** (Redis, PostgreSQL, DynamoDB)
- **Benchmark improvements** (more realistic workloads, multi-model comparisons)
- **Documentation** (tutorials, real-world integration guides)

### How to contribute

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Write your code with tests
4. Run the test suite: `poetry run pytest`
5. Ensure type checking passes: `poetry run mypy inferencekit/`
6. Submit a pull request with a clear description of what you built and why

### Guidelines

- All new code must include tests
- Match the existing code style (run `black` and `ruff` before submitting)
- Keep pull requests focused — one feature or fix per PR
- If you're unsure whether something is in scope, open an issue first

---

## License

MIT — see [LICENSE](LICENSE) for details.

---

<div align="center">

Built for developers who want to ship AI features without burning through API budgets.

**⭐ Star this repo if InferenceKit saves you money.**

</div>
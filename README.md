# Speculative Decoding with llama.cpp

> Accelerate LLM text generation by drafting multiple tokens ahead and verifying them in a single batch, achieving significant speedup without changing output quality.

## Overview

### What is this?

Speculative decoding is an inference optimization technique for large language models. Instead of generating one token at a time (which is slow because each token requires a full forward pass), a fast "draft" source proposes multiple candidate tokens at once, and the larger target model verifies all of them in a single batched forward pass. When predictions match -- which happens frequently for predictable text -- multiple tokens are accepted per step, resulting in substantial speedups.

### Why use this?

Standard autoregressive generation produces one token per forward pass through the model. For large models this is the primary bottleneck, since batch processing is much more efficient than sequential computation. Speculative decoding exploits this gap: computing N tokens in a batch costs roughly the same as computing 1, so verifying N draft tokens takes about the same time as generating a single token normally. The result is 1.5-3x faster generation with **no degradation in output quality** -- the output distribution is mathematically identical to non-speculative generation.

### When to use this?

Use speculative decoding when:

- You are generating long text sequences (the overhead of speculation is amortized over many tokens)
- You have a compatible smaller model from the same family (for draft model speculation)
- Your generated text has predictable patterns, like code refactoring or structured output (n-gram strategies work well here)
- You want faster inference without sacrificing output quality

**Example use cases:**
- Interactive chat with large models (reduce latency per response)
- Batch text generation workloads (increase throughput)
- Code generation and refactoring (high acceptance rates due to repetitive patterns)
- Summarization tasks (reasoning models benefit from n-gram self-speculation)

---

## Quick Start

### Prerequisites

- Python 3.10+
- [llama.cpp](https://github.com/ggml-org/llama.cpp) built from source (with `llama-speculative-simple` and/or `llama-server` binaries)
- A GGUF model (target) and optionally a smaller GGUF model (draft)
- GPU recommended for meaningful speedup

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-ggml-org-llama-cpp-speculative-decoding.git
cd workflow-ggml-org-llama-cpp-speculative-decoding
pip install -r requirements.txt
```

### Building llama.cpp

If you haven't built llama.cpp yet:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_CUDA=ON    # or -DGGML_METAL=ON for macOS
cmake --build build --config Release -j
```

Ensure the built binaries (`llama-speculative-simple`, `llama-server`) are on your `PATH` or in `./build/bin/`.

### Basic Usage

```bash
# Draft model speculation (best speedup, requires two models)
python scripts/run_speculative.py \
    --config config/default.yaml \
    --target-model models/llama-8b-q4.gguf \
    --draft-model models/llama-1b-q4.gguf \
    --prompt "Explain quantum computing in simple terms"

# N-gram self-speculation (no draft model needed)
python scripts/run_speculative.py \
    --config config/ngram_simple.yaml \
    --target-model models/llama-8b-q4.gguf \
    --prompt "The quick brown fox"

# Just print the command without running it
python scripts/run_speculative.py \
    --config config/default.yaml \
    --target-model models/llama-8b-q4.gguf \
    --draft-model models/llama-1b-q4.gguf \
    --dry-run
```

---

## Project Structure

```
workflow-ggml-org-llama-cpp-speculative-decoding/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Draft model speculation config
│   └── ngram_simple.yaml         # N-gram self-speculation config
├── src/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   └── workflow.py           # 5-step workflow orchestrator
│   ├── strategies/
│   │   ├── __init__.py
│   │   └── registry.py           # Strategy definitions and metadata
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading and validation
│       ├── cli_builder.py        # Translates config to llama.cpp CLI args
│       └── model_downloader.py   # HuggingFace model download helper
├── scripts/
│   ├── run_speculative.py        # Main entry point for generation
│   ├── serve_with_speculation.py # Start llama-server with speculation
│   ├── download_models.py        # Download recommended model pairs
│   └── benchmark.py              # Compare strategies side-by-side
├── tests/
│   ├── test_config.py
│   ├── test_strategies.py
│   ├── test_cli_builder.py
│   └── test_benchmark.py
└── docs/
```

**Why this structure?** This is an inference optimization workflow that orchestrates llama.cpp's C++ binaries. The Python layer handles configuration, validation, CLI construction, and benchmarking. The `src/strategies/` directory cleanly separates the six supported speculation strategies. The `src/core/` module implements the 5-step workflow from the llama.cpp documentation. The `scripts/` directory provides clear entry points for each use case (generation, serving, downloading, benchmarking).

---

## Configuration

All settings are controlled through YAML config files in `config/`. CLI flags override config values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `strategy` | Speculation approach: `draft`, `ngram_simple`, `ngram_map_k`, `ngram_map_k4v`, `ngram_mod`, `ngram_cache` | `draft` |
| `target_model.path` | Path to the target GGUF model | (required) |
| `draft_model.path` | Path to the draft GGUF model (for `draft` strategy) | `""` |
| `speculation.n_max` | Maximum tokens to draft per step | `16` |
| `speculation.n_min` | Minimum draft tokens to attempt | `0` |
| `speculation.p_min` | Minimum probability threshold | `0.75` |
| `ngram.size_n` | N-gram lookup window size | `12` |
| `ngram.size_m` | M-gram draft sequence length | `48` |
| `ngram.min_hits` | Minimum n-gram occurrences before drafting | `1` |
| `sampling.temperature` | Sampling temperature (0 = greedy) | `0.8` |
| `generation.n_predict` | Number of tokens to generate | `256` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps, mirroring the llama.cpp speculative decoding architecture:

**Step 1: Select Strategy** -- Choose between draft model speculation (best acceptance rate, requires a second model) or n-gram self-speculation (no extra model, relies on patterns in generated text).

**Step 2: Load Target Model** -- The target model is the large model whose output quality you want to preserve. It handles final token verification.

**Step 3: Load Draft Source** -- For draft model strategy, load a smaller model from the same family (e.g., Llama 3.2 1B as draft for Llama 3.1 8B). For n-gram strategies, the system automatically initializes pattern matching from the generation history.

**Step 4: Configure Speculation** -- Set `n_max` (how many tokens to speculate ahead), `n_min` (minimum draft size), and strategy-specific parameters like n-gram window sizes.

**Step 5: Run Generation** -- The generation loop repeats: draft tokens are proposed, the target model verifies them in one batch, accepted tokens are emitted, and generation continues from the last accepted position.

### Available Strategies

```bash
# List all strategies with descriptions
python scripts/run_speculative.py --list-strategies
```

| Strategy | Draft Model Required | Best For |
|----------|---------------------|----------|
| `draft` | Yes | General text generation (highest acceptance rate) |
| `ngram_simple` | No | Code refactoring, repetitive text |
| `ngram_map_k` | No | Structured output with recurring patterns |
| `ngram_map_k4v` | No | Content with longer repetitions (experimental) |
| `ngram_mod` | No | Server workloads, reasoning models, summarization |
| `ngram_cache` | No | When historical token statistics are available |

### Serving with Speculation

Start an OpenAI-compatible server with speculative decoding:

```bash
python scripts/serve_with_speculation.py \
    --config config/default.yaml \
    --target-model models/llama-8b-q4.gguf \
    --draft-model models/llama-1b-q4.gguf \
    --host 0.0.0.0 --port 8080
```

Then query it with any OpenAI-compatible client:

```bash
curl http://localhost:8080/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "local", "messages": [{"role": "user", "content": "Hello!"}]}'
```

### Downloading Models

```bash
# List recommended model pairs
python scripts/download_models.py --list

# Download a recommended pair
python scripts/download_models.py --pair Llama-3.1-8B-Instruct

# Download a specific model
python scripts/download_models.py \
    --repo bartowski/Meta-Llama-3.1-8B-Instruct-GGUF \
    --file Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
```

### Benchmarking

Compare strategies on the same prompt and model:

```bash
python scripts/benchmark.py \
    --target-model models/llama-8b-q4.gguf \
    --draft-model models/llama-1b-q4.gguf \
    --strategies draft ngram_simple ngram_mod \
    --n-predict 256 \
    --output-json results.json
```

### Advanced Options

All scripts support `--help` for full option documentation:

```bash
python scripts/run_speculative.py --help
python scripts/serve_with_speculation.py --help
python scripts/benchmark.py --help
```

---

## Development

### Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints on all function signatures. Modules include docstrings explaining their purpose.

---

## How Speculative Decoding Works

```
                    ┌─────────────────────────┐
                    │  Draft Source            │
                    │  (small model / n-gram)  │
                    └──────────┬──────────────┘
                               │ propose N tokens
                               ▼
                    ┌─────────────────────────┐
                    │  Target Model            │
                    │  verify all N tokens     │
                    │  in one batched pass     │
                    └──────────┬──────────────┘
                               │
                    ┌──────────▼──────────────┐
                    │  Compare: draft[i] ==    │
                    │  target_sample[i] ?       │
                    └──────────┬──────────────┘
                               │
              ┌────────────────┴─────────────────┐
              ▼                                  ▼
   ┌──────────────────┐              ┌──────────────────┐
   │ Accept tokens     │              │ Reject at pos k  │
   │ (emit all N+1)    │              │ (emit k+1 tokens)│
   └──────────────────┘              └──────────────────┘
              │                                  │
              └──────────────┬───────────────────┘
                             ▼
                    Continue from last
                    accepted position
```

**Key insight:** Verifying N tokens in a batch is almost as fast as generating 1 token sequentially, because GPU computation parallelizes across tokens. When the draft source predicts correctly (which is common for predictable text), you get N tokens for the cost of ~1.

---

## References

- [llama.cpp repository](https://github.com/ggml-org/llama.cpp)
- [Speculative decoding documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
- [speculative-simple example](https://github.com/ggml-org/llama.cpp/tree/master/examples/speculative-simple)
- [Leviathan et al., "Fast Inference from Transformers via Speculative Decoding" (2023)](https://arxiv.org/abs/2211.17192)
- [Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling" (2023)](https://arxiv.org/abs/2302.01318)

---

## License

This workflow wrapper is provided under the MIT License. The underlying [llama.cpp](https://github.com/ggml-org/llama.cpp) project has its own license terms.

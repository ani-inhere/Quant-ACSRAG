# QuantRAG

You find a quant finance paper with a strategy you want to try. Turning it into code takes an afternoon, and somewhere along the way a 20-day window quietly becomes 30. QuantRAG is built to catch that.

Give it your papers, then ask how a method works or ask it to write the strategy. It finds the relevant sections, cites them, and checks its own work before showing it to you:

- Every number you can tune in the code has to appear in the paper.
- The strategy has to get through a full backtest in a sandbox with no network access.

If a check fails, the model gets the error and tries again, a limited number of times. If the papers don't cover your question, it says so instead of guessing.

It all runs on your own machine, so your papers and strategies stay there.

## Try it in two minutes

You need Python 3.11 or newer. This setup uses small stand-ins for the real models, so you don't need a GPU, Docker or any model downloads.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,stats]"
quantrag ask --test-stack "How is the half-life of the spread computed?"
```

The stand-in LLM only returns canned answers. It shows you how the pipeline behaves, not how good a real model's answers are.

## Run it for real

You need [Ollama](https://ollama.com), or any OpenAI-compatible server such as vLLM or llama.cpp.

```bash
pip install -e ".[models,stats]"
ollama pull gemma4:12b
quantrag ingest data/papers
quantrag serve
```

Then open http://127.0.0.1:8000 for the web UI, or `/docs` for the API reference.

- To use a different model, set `QUANTRAG_LLM_MODEL`.
- To read PDFs, also run `pip install -e ".[pdf]"`.
- The embedding and reranker models download the first time. After that you can unplug the network.

### Or use Docker

This starts the API, Qdrant and Ollama together. The compose file expects an NVIDIA GPU; without one, delete the `deploy:` block under `ollama`.

```bash
docker compose up -d --build
docker compose exec ollama ollama pull gemma4:12b
curl -X POST localhost:8000/v1/documents/ingest -H "Content-Type: application/json" -d '{}'
```

## What it looks like

```text
$ quantrag ask "Implement the Ornstein-Uhlenbeck pairs trading strategy" --interface portfolio
[        route]     0.0 ms  {"intent": "implement", "decided_by": "keywords"}
[     retrieve]     7.6 ms  {"query": "the Ornstein-Uhlenbeck pairs trading strategy", "candidates": 20}
[        grade]     0.0 ms  {"grade": "correct", "best_relevance": 1.0, "kept": 11}
[build_context]     0.2 ms  {"sources": ["[S1] Pairs Trading ... - 1. Spread Construction, Eq. (1, 2)", ...]}
[     generate]  ...
[       verify]  1169.5 ms  {"passed": true, "refused": false, "issues": []}
[     finalize]     0.0 ms  {"status": "verified"}
```

Every answer ends up as one of three things: **verified**, **unverified** (it ran out of retries) or **abstained** (the papers didn't have it).

## How it works

```mermaid
flowchart TD
    Q([Question]) --> route[Explain or implement?]
    route --> retrieve["Search<br/>by meaning and by keyword"]
    retrieve --> grade{"Is the evidence<br/>good enough?"}
    grade -- yes --> context[Pull in the full sections]
    grade -- "not quite, can retry" --> rewrite[Reword the search]
    rewrite --> retrieve
    grade -- "partly, out of retries" --> context
    grade -- "no, out of retries" --> abstain[Abstain]
    context --> generate[Write answer and code]
    generate --> verify{"Check citations,<br/>numbers and backtest"}
    verify -- "problems, can retry" --> generate
    verify -- "passed or out of retries" --> final([Verified or unverified])
    abstain --> final2([Abstained])
```

The pipeline is a [LangGraph](https://langchain-ai.github.io/langgraph/) state machine. It borrows from three ideas in the research literature:

- **Adaptive RAG** (Jeong et al., 2024): different questions get different treatment. "Explain" pulls the best sections from any paper. "Implement" reads the whole method from a single paper.
- **Corrective RAG** ([Yan et al., 2024](https://arxiv.org/abs/2401.15884)): search results are graded before they're used, and weak ones trigger a reworded search.
- **Self-RAG** ([Asai et al., 2024](https://arxiv.org/abs/2310.11511)): the answer is checked against its sources. Here that's done by ordinary code, not by another model.

On top of those, the generated code is actually run.

### Some choices, and why

- **A reranker grades the search results, not an LLM.** It's much cheaper, and the GPU is already busy writing.
- **Plain code does the checking.** It gives the same verdict every time and can point at the exact line that's wrong.
- **One paper per implementation.** Otherwise a number from one paper could vouch for a wrong value taken from another.
- **Equations stay whole.** Documents are split by their structure, and a formula, table or code block is never cut in half.

## API

| Method | Route | What it does |
|---|---|---|
| `POST` | `/v1/query` | Ask a question; get the answer, sources, check results and a step-by-step trace |
| `POST` | `/v1/query/stream` | The same, streamed one step at a time |
| `POST` | `/v1/documents/ingest` | Index a file or folder inside `data/` |
| `POST` | `/v1/documents/upload` | Upload a PDF or Markdown file and index it |
| `GET` | `/v1/jobs/{id}` | Check on an indexing job |
| `GET` | `/v1/documents` | List indexed documents |
| `DELETE` | `/v1/documents/{id}` | Remove a document |
| `GET` | `/healthz`, `/readyz` | Is it up, and is it ready? |

A query looks like this:

```json
{"question": "Implement the Bollinger z-score strategy", "intent": "implement", "interface": "single"}
```

## Settings

Set these as environment variables or in a `.env` file. Each name starts with `QUANTRAG_`, so `LLM_MODEL` is really `QUANTRAG_LLM_MODEL`.

| Name | Default | What it controls |
|---|---|---|
| `LLM_BACKEND` | `ollama` | `ollama`, `openai` (any compatible server) or `scripted` |
| `LLM_URL` | `http://127.0.0.1:11434` | Where the model server is |
| `LLM_MODEL` | `gemma4:12b` | Which model to use |
| `QDRANT_LOCATION` | stored on disk | A Qdrant server URL, or `:memory:` |
| `EMBEDDING_BACKEND` | `fastembed` | `hashing` for tests |
| `RERANKER_BACKEND` | `fastembed` | `lexical` for tests |
| `RELEVANCE_UPPER`, `RELEVANCE_LOWER` | `0.6`, `0.3` | How strict the evidence grading is |
| `MAX_RETRIEVAL_ROUNDS`, `MAX_REVISIONS` | `2`, `2` | How many times it may retry searching or rewriting |
| `USE_LLM_ROUTER` | `false` | Let the LLM decide explain or implement, instead of keywords |
| `USE_LLM_REWRITER` | `true` | Let the LLM reword weak searches |
| `RUN_GENERATED_CODE` | `true` | Backtest generated strategies in the sandbox |
| `API_KEY` | not set | If set, `/v1` routes require it in an `X-API-Key` header |

## Testing

```bash
pytest -q
quantrag eval --test-stack
```

There are 85 tests. The evaluation runs 12 search questions and 5 paper-to-code cases against the four sample notes in `data/papers`.

**Search** (hit@4 means the right section was among the four sent to the LLM; MRR rewards ranking it higher)

| Method | Reranked | hit@4 | hit@1 | MRR |
|---|---|---|---|---|
| By meaning | no | 0.92 | 0.42 | 0.67 |
| By meaning | yes | 1.00 | 0.83 | 0.90 |
| By keyword (BM25) | no | 1.00 | 0.83 | 0.90 |
| By keyword (BM25) | yes | 1.00 | 0.83 | 0.90 |
| Both | no | 1.00 | 0.50 | 0.75 |
| Both | yes | 1.00 | 0.83 | 0.90 |

**Paper to code**

| Case | Result | Search retries |
|---|---|---|
| Bollinger mean reversion | verified | 0 |
| Pairs trading (Ornstein-Uhlenbeck) | verified | 2 |
| Time-series momentum | verified | 0 |
| Logistic direction | verified | 2 |
| Kalman filter (not in the papers) | abstained | 2 |

Don't read too much into these numbers. They come from the stand-in models, so they show the plumbing works, not how well a real model does. For that, run `quantrag eval` with the real setup.

## What's where

```text
.
├── src/quantrag/
│   ├── agent/          the state machine and its steps
│   ├── ingestion/      reading and splitting documents
│   ├── retrieval/      search, reranking and storage
│   ├── llm/            model clients and prompts
│   ├── verification/   the checks and the sandbox
│   ├── api/            web server and UI
│   ├── strategies/     hand-written versions of the sample strategies
│   ├── backtest/       backtest engine and made-up market data
│   ├── evaluation/     test questions and scoring
│   └── security/       blocks outside network connections
├── data/               sample notes and uploads
├── notebooks/          the code again, as notebooks you can annotate
├── tests/
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

Running a notebook writes its cells back over the matching source files, so keep the two in step.

## Before you trade on it

- **Read the code.** The number check proves a value appears in the paper, not that it's used in the right place.
- **The network block is partial.** It covers QuantRAG and the sandbox, not Ollama or Qdrant. Use a firewall if you need a guarantee.
- **The grading thresholds are tuned for `bge-reranker-base`.** If you change the reranker, retune them.
- **On-disk Qdrant allows one process at a time.** To use the API and command line together, run a Qdrant server.
- **The sample notes are made up for testing.** They aren't published research, and results on real PDFs depend on how well the PDF is parsed.

# QuantRAG

**Offline, self-correcting RAG that turns quantitative-finance papers into verified, backtestable Python strategies.**

Ask QuantRAG how a method works, or ask it to implement one. It retrieves the relevant sections of
your papers, grades its own retrieval, rewrites the search when the evidence is weak, answers with
equation-level citations, and then **checks its answer before you see it**: every tunable parameter in
the generated code must be stated in the paper, and the strategy class must run a full backtest in a
network-blocked sandbox. When a check fails, the error goes back to the model and it revises.

Everything runs on your machine: Qdrant, FastEmbed (ONNX) embeddings and reranker, and any local LLM
served by Ollama, vLLM or llama.cpp. No paper text or strategy logic leaves the machine.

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

## Architecture: Agentic Corrective RAG with self-verification

QuantRAG is an **agentic, corrective RAG pipeline** orchestrated as a LangGraph state machine. It
combines three published ideas and adds a fourth that matters for code:

| Pattern | Idea | How QuantRAG implements it |
|---|---|---|
| **Adaptive RAG** (Jeong et al., 2024) | Route each query to the strategy that fits it | A router sends a request down the *explain* path (best sections from any paper) or the *implement* path (the whole method of one paper, under a token budget). Keyword rules by default, or an LLM with a JSON-schema output. |
| **Corrective RAG** ([Yan et al., 2024](https://arxiv.org/abs/2401.15884)) | A lightweight evaluator grades retrieval as correct / ambiguous / incorrect and triggers corrective actions | The cross-encoder's relevance scores are the evaluator. *Correct* keeps only chunks above the lower threshold. *Ambiguous* and *incorrect* rewrite the query (LLM or domain glossary) and retrieve again. Because the system is offline, the fallback is query rewriting, not web search; if evidence stays weak, it **abstains**. |
| **Self-RAG** ([Asai et al., 2024](https://arxiv.org/abs/2310.11511)) | The model critiques whether its output is supported by the passages | Instead of a fine-tuned critic, deterministic critics verify the answer: valid citations, and every numeric parameter grounded in the source text (parsed with Python's `ast`). |
| **Execution feedback** | Run generated code and repair it from the error | The strategy class runs a backtest on synthetic data in an isolated subprocess. Tracebacks and unsupported parameters are fed back for a bounded number of revisions. |

```mermaid
flowchart TD
    Q([Question]) --> route[Route: explain or implement]
    route --> retrieve["Hybrid retrieval<br/>dense + BM25, RRF fusion"]
    retrieve --> grade{"Grade evidence<br/>cross-encoder"}
    grade -- correct --> context["Small-to-big context<br/>child chunks to parent sections"]
    grade -- "ambiguous / incorrect,<br/>rounds left" --> rewrite[Rewrite query]
    rewrite --> retrieve
    grade -- "ambiguous, no rounds left" --> context
    grade -- "incorrect, no rounds left" --> abstain[Abstain]
    context --> generate[Generate answer + code]
    generate --> verify{"Verify<br/>citations, parameters,<br/>sandbox backtest"}
    verify -- "issues, revisions left" --> generate
    verify -- "passed or budget spent" --> final([verified / unverified])
    abstain --> final2([abstained])
```

## Features

- **Hybrid search in Qdrant**: dense (`bge-base-en-v1.5`) and sparse BM25 vectors on the same point,
  fused with Reciprocal Rank Fusion in one `query_points` call, then reranked by `bge-reranker-base`.
- **Math-aware parent-child chunking**: splits on Markdown structure, never cuts a `$$ … $$` equation,
  table or code block. Children are searched; full sections go to the LLM.
- **Grounded answers**: every source is labelled (`[S1] Paper - Section, Eq. (3, 4)`) and citations
  are checked against the sources the model actually saw.
- **Parameter faithfulness check**: argument defaults and constants in the code must appear in the
  paper's prose; a changed parameter (20 → 30, 1.5 → 2.0) is flagged with its line number.
- **Sandboxed execution**: generated code runs with `python -I` in a subprocess, under a timeout, with
  every non-loopback socket blocked.
- **Incremental ingestion**: content hashes skip unchanged files; re-indexing replaces a document
  atomically in both the vector index and the SQLite document store.
- **Production API**: FastAPI with versioned routes, background ingestion jobs, file upload,
  Server-Sent Events streaming of each pipeline step, optional API key, request IDs, JSON logs,
  liveness and readiness probes.
- **Pluggable models**: Ollama, or any OpenAI-compatible server (vLLM, llama.cpp, LM Studio), with
  JSON-schema structured outputs for routing and query rewriting.
- **Offline guard**: the process refuses DNS and connections to anything except loopback and the
  services you configured.
- **Evaluation suite**: retrieval ablation (dense / sparse / hybrid × rerank) and an end-to-end
  paper → verified backtest evaluation.
- **Runs without models for development**: hashing encoders, a lexical reranker and a scripted LLM
  let the 85 tests and both evaluations run on CI with no GPU, Docker or downloads.

## Quick start

### 1. Development 

```bash
python -m venv .venv && source .venv/bin/activate      
pip install -e ".[dev,stats]"
pytest -q                                              
quantrag eval --test-stack                              
quantrag ask --test-stack "How is the half-life of the spread computed?"
```

### 2. Full local stack

```bash
pip install -e ".[models,stats]"        # FastEmbed ONNX models, run on CPU
ollama pull gemma4:12b                  # or any model; set QUANTRAG_LLM_MODEL
quantrag ingest data/papers             # embedded Qdrant on disk under storage/
quantrag serve                          # http://127.0.0.1:8000  (UI)  and  /docs  (OpenAPI)
quantrag eval                           # evaluation with the real models
```

PDFs need `pip install -e ".[pdf]"` (Marker). Embeddings and the reranker download once on first use;
after that, everything works with the network disconnected.

### 3. Docker Compose (API + Qdrant + Ollama)

```bash
docker compose up -d --build
docker compose exec ollama ollama pull gemma4:12b
curl -X POST localhost:8000/v1/documents/ingest -H "Content-Type: application/json" -d '{}'
```

The image bakes in the embedding and reranker models, so containers run offline. All ports bind to
`127.0.0.1`.

## API

| Method | Route | Purpose |
|---|---|---|
| `POST` | `/v1/query` | Run the pipeline; returns answer, sources, verification report and step trace |
| `POST` | `/v1/query/stream` | Same, streamed as Server-Sent Events, one event per pipeline step |
| `POST` | `/v1/documents/ingest` | Index a file or folder under `data/` (background job) |
| `POST` | `/v1/documents/upload` | Upload a PDF / Markdown file and index it (background job) |
| `GET` | `/v1/jobs/{id}` | Job status and results |
| `GET` / `DELETE` | `/v1/documents`, `/v1/documents/{id}` | List or remove documents |
| `GET` | `/healthz`, `/readyz` | Liveness; readiness of vector index and LLM |

```json
POST /v1/query
{"question": "Implement the Bollinger z-score strategy", "intent": "implement", "interface": "single"}
```

## Configuration

All settings are environment variables with the `QUANTRAG_` prefix (or a `.env` file; see `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `LLM_BACKEND` | `ollama` | `ollama`, `openai` (any OpenAI-compatible server) or `scripted` |
| `LLM_URL` / `LLM_MODEL` | `http://127.0.0.1:11434` / `gemma4:12b` | Model server and model |
| `QDRANT_LOCATION` | embedded on disk | `http://host:6333` for a Qdrant server, `:memory:` for tests |
| `EMBEDDING_BACKEND` / `RERANKER_BACKEND` | `fastembed` | `hashing` / `lexical` stand-ins for tests |
| `RELEVANCE_UPPER` / `RELEVANCE_LOWER` | `0.6` / `0.3` | Corrective-RAG grading thresholds (per reranker) |
| `MAX_RETRIEVAL_ROUNDS` / `MAX_REVISIONS` | `2` / `2` | Budgets for the two correction loops |
| `USE_LLM_ROUTER` / `USE_LLM_REWRITER` | `false` / `true` | LLM routing and query rewriting |
| `RUN_GENERATED_CODE` | `true` | Sandbox backtest of generated strategies |
| `API_KEY` | unset | Require `X-API-Key` on `/v1` routes |

## Evaluation

`quantrag eval --test-stack` on the four bundled research notes, using the lightweight stand-in
models and a scripted LLM that answers with the reference strategies:

**Retrieval ablation** (12 golden questions; hit@4 = right section among the 4 sent to the LLM)

| Retrieval | Rerank | hit@4 | hit@1 | MRR |
|---|---|---|---|---|
| dense | no | 0.92 | 0.42 | 0.67 |
| dense | yes | 1.00 | 0.83 | 0.90 |
| sparse (BM25) | no | 1.00 | 0.83 | 0.90 |
| hybrid (RRF) | no | 1.00 | 0.50 | 0.75 |
| hybrid (RRF) | yes | 1.00 | 0.83 | 0.90 |

**Paper → verified backtest**

| Case | Status | Retrieval rounds | Parameter recall | Runs in sandbox |
|---|---|---|---|---|
| Bollinger mean reversion | verified | 0 | 100% | ✓ |
| OU pairs trading | verified | 2 | 100% | ✓ |
| Time-series momentum | verified | 0 | 100% | ✓ |
| Logistic direction | verified | 2 | 100% | ✓ |
| Out-of-corpus (Kalman filter) | abstained | 2 | — | — |

These numbers test the pipeline, not the models: the dense encoder here is a hashing stand-in (so
BM25 alone does as well as hybrid), and the LLM is scripted. Run `quantrag eval` with the real models
to measure retrieval quality and the LLM. The test suite also covers the correction loops directly:
an injected wrong parameter and a crashing strategy are both caught and fixed in one revision.

## Project structure

```text
src/quantrag/
├── agent/          LangGraph state machine (graph.py) and its steps: router, grader, query rewriter
├── retrieval/      encoders, Qdrant hybrid index, SQLite document store, rerankers, retriever
├── ingestion/      parsing (Markdown, PDF via Marker), math-aware chunking, incremental pipeline
├── verification/   citation + parameter checks, sandbox runner, verifier
├── llm/            Ollama / OpenAI-compatible / scripted clients, prompts and output schemas
├── api/            FastAPI app, schemas, streaming web UI
├── backtest/       event-driven engine and synthetic market data
├── strategies/     reference implementations of the four bundled papers
├── evaluation/     golden datasets, retrieval ablation, generation evaluation
├── security/       offline network guard
├── service.py      QuantRAG: wires everything from Settings
└── cli.py          quantrag ingest | ask | eval | serve
notebooks/          every module as an annotatable notebook (%%writefile cells)
data/papers/        four synthetic research notes used as fixtures
tests/              85 tests
```

## Design decisions

- **LangGraph over a hand-written loop**: the two correction loops (retrieval and revision) are
  explicit, bounded edges in a graph that can be streamed step by step and inspected in tests.
- **Cross-encoder as the CRAG evaluator** instead of an LLM grader: one forward pass per candidate on
  CPU, versus an LLM call per chunk on a GPU that is already busy generating.
- **Deterministic critics** instead of LLM-as-judge: parameter grounding and execution checks are
  repeatable, fast and explainable, and their findings make precise revision feedback.
- **One paper per implementation context**: mixing papers would let a number from another paper
  vouch for a wrong parameter.
- **Embedded Qdrant by default, Qdrant server in Compose**: zero setup for one user; the same code
  path scales to a shared server.
- **SQLite for parent sections and jobs**: transactional, concurrent-read safe, no extra service.

## Limitations

- The parameter check proves a number is *stated* in the paper, not that it is used in the right
  place. Read generated code before trading on it.
- The offline guard covers the QuantRAG process and the sandbox, not the Ollama or Qdrant processes;
  add a firewall rule for a hard guarantee.
- Grading thresholds depend on the reranker; the defaults are set for `bge-reranker-base`. The
  lexical stand-in used in tests cannot always separate off-topic questions that share a word with
  the corpus.
- Embedded Qdrant allows one process at a time; use the Qdrant server for the API and CLI together.
- The bundled papers are short synthetic notes; results on real arXiv PDFs depend on Marker's parsing.

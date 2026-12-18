# Implemented architecture

This describes the current CLI and the separate research/evaluation code. The historical HTTP gateway is no longer the supported interactive application.

## Native CLI chat path

```mermaid
flowchart LR
  C[CLI prompt] --> V[Configuration and tier validation]
  V -->|nemotron-decision| N[Nemotron via loopback Ollama]
  V -->|success-cascade| D[In-process DistilBERT]
  V -->|laya-choice| L[In-process Laya]
  N -->|failed or below the configured cutoff| D
  N --> G[Selected generation backend]
  D --> G
  L --> G
  V -->|explicit tier| G
  G --> R[CLI response]
```

`route`, `chat --model auto`, and automatic terminal UI turns use the configured policy. Nemotron receives a typed question with eligible tiers as choices. The CLI validates its response and can fall back to the trained DistilBERT success cascade. Explicit tier choices bypass decision inference. Local generation uses the Ollama OpenAI-compatible endpoint. Frontier generation requires independent budget admission even when a router selects it.

The CLI opens outbound connections to model backends. The Laya comparison runs in-process and uses the optional dependency pinned in `requirements/laya.txt`. Nemotron uses the existing Ollama process, and the trained fallback loads its DistilBERT artifact in-process. [Setup and routing behavior](ROUTER.md).

## Evaluation data path

```mermaid
flowchart LR
  D[Pinned GSM8K / MMLU / MBPP] --> M[Private frozen prompt manifest]
  M --> E[Bounded explicit-tier runner]
  E --> O[Raw result and attempts]
  O --> S[Math / choice / Docker code scorer]
  S --> K[Atomic compatible checkpoint]
  K --> Q[Quality and audit reports]
  K --> L[Training-only hindsight labels]
  O --> C[Usage and cost accounting]
```

`evaluation/datasets.py` formats source rows and retains source IDs, revision, answer provenance, and private MBPP tests. `manifest.py` selects 2,500 prompts with a fixed seed, groups normalized duplicates, and assigns project train/validation/test splits. Only an ID/hash index is tracked; raw source rows and the full manifest are ignored under `data/day2_sources/` and `runs/`. The project test split is gated from normal evaluation commands.

`records.py` defines immutable prompt, result, and attempt records. Outcomes distinguish correct, incorrect, parse error, backend error, evaluator error, and blocked scoring. `runner.py` applies request, token, concurrency, retry, deadline, and paid-call limits. It records real transport outcomes and does not substitute mocks when a backend is down. `checkpoint.py` atomically stores completed compatible prompt/tier results; the original run ID and timing remain available on reuse. Reports read an explicit run file so failed attempts are not hidden by successful checkpoints.

`scoring.py` handles explicit numerical and conservative A–D extraction. Coding completions go to `sandbox.py`, which invokes a bounded Docker container with no network or writable project mount. It never falls back to executing generated code on the host. `audit.py` exports private development rows marked pending review. `oracle.py` labels only complete training observations with comparable costs. `cost.py` separates known charges, rate-based API estimates, unknown costs, and modeled allocated capacity. `report.py` states coverage and denominators. `serving.py` and `latency.py` keep controlled client traffic measurements separate from answer-quality collection.

## Trust and measurement boundaries

- Source benchmark answers and MBPP tests are private evaluation inputs. They are not placed in model prompts except for the task text and MMLU choices.
- Docker reduces the risk of running generated code; it is not an absolute security boundary. The pinned image must be present and Docker Engine running.
- Application-side budget counters are local to a process and are not provider billing limits. A concurrent provider may bill attempts whose usage cannot be recovered after a transport failure.
- `first_visible_s` measures the first nonempty streamed text at the client. It is not GPU execution time. Provider token counts are used only when actually returned.
- No quality, cost, or latency claim about live models can be drawn from the current two failed local attempts.

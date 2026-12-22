# Open Model Gateway

[![Offline regression](https://github.com/Arwin-K/open-model-gateway/actions/workflows/offline.yml/badge.svg)](https://github.com/Arwin-K/open-model-gateway/actions/workflows/offline.yml)

A terminal application for routing prompts between local language models on Apple Silicon. It supports NVIDIA Nemotron 3.5 Decision through Ollama, a trained DistilBERT fallback, and an in-process Laya comparison. The research asks how much 7B model use a router can avoid while preserving answer quality.

## What the benchmark found

On 500 validation prompts, Nemotron made all 500 decisions and selected the local 1.5B model 497 times. It achieved **326/500 correct completions (65.2%)**. Always using the 7B model achieved **402/500 (80.4%)**. The configured DistilBERT cascade matched the 7B baseline and also selected it for every prompt. [Technical report](docs/TECHNICAL_REPORT.md) · [Validation data and confidence intervals](evidence/release-router-validation-20261222.json)

![Correct completion rates for seven policies across 500 matched validation prompts](docs/figures/routing-validation.png)

## Try it on a Mac

Install Python 3.11–3.14, `uv`, and [Ollama](https://docs.ollama.com/). Start Ollama locally and run from a checkout:

```bash
uv sync --locked --extra ui
ollama pull qwen2.5:1.5b
uv run --locked laya-gateway chat --model small --no-web 'What is 7 times 8?'
```

For automatic model selection, use Ollama 0.40.23 or a later compatible release and pull the 7B generator and Nemotron weights:

```bash
ollama pull qwen2.5:7b
ollama pull nemotron-3.5-decision:8b-nvfp4
export LAYA_GATEWAY_ROUTER_POLICY=nemotron-decision
export LAYA_GATEWAY_WEB=off
uv run --locked laya-gateway route 'What is 7 times 8?'
uv run --locked laya-gateway chat --show-route 'What is 7 times 8?'
uv run --locked --extra ui laya-gateway ui
```

The route output shows the selected generator and the policy that made the choice. For the trained fallback, install the pinned native inference dependencies and point `LAYA_GATEWAY_ROUTER_ARTIFACT` at an exported DistilBERT artifact compatible with your generation models. The artifact is built locally using the training recipe and stored under ignored `runs/`. Frontier generation requires explicit credentials, pricing, and spending limits. [Router settings, fallback, and training](docs/ROUTER.md)

The Mac smoke produced this route and answer:

```text
route: small (qwen2.5:1.5b) via nemotron-decision in 846 ms: Nemotron chose small (choice probability 0.999)
The product of 7 times 8 is 56.
```

## Reproduce the research

The frozen benchmark has **2,500 prompts** from GSM8K, MMLU, and sanitized MBPP, with 1,500 training, 500 validation, and 500 held-out IDs. The checkout contains the metadata index. The preparation command reconstructs the private manifest from pinned snapshots.

```bash
uv sync --locked --extra evaluation --extra test
uv run --locked --extra evaluation laya-gateway eval-prepare
uv run --locked laya-gateway eval-run --split validation --tier small --tier medium \
  --max-prompts 1 --max-requests 2 --max-tokens 10000 --output-tokens 32 --concurrency 1
```

Run `make verify` for offline tests and `make build` for a source archive and wheel. Benchmark code evaluation uses Docker. The Colab notebooks cover DistilBERT training and vLLM experiments on NVIDIA GPUs. [Evaluation workflow](docs/EVALUATION_WORKFLOW.md) · [Colab notebooks](notebooks/README.md) · [Engineering status](docs/STATUS.md)

## Project map

| Path | Contents |
| --- | --- |
| [`src/laya_gateway`](src/laya_gateway) | CLI, routing, verification, caching, and evaluation |
| [`tests`](tests) and [`.github/workflows`](.github/workflows) | Offline regression and packaging checks |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | CLI request flow and research boundaries |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) and [`evidence`](evidence) | Run conditions, raw measurements, and historical results |
| [`docs/PORTFOLIO_NOTES.md`](docs/PORTFOLIO_NOTES.md) | Résumé bullets and interview examples linked to measured results |
| [`docs/HISTORY.md`](docs/HISTORY.md) | Earlier HTTP gateway, deployment, and Jev research |

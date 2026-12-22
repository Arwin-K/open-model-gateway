# Local model routing on Apple Silicon

## Summary

This project evaluates whether a local decision model can send more requests to a 1.5B generator while preserving the quality of a 7B generator. The application is a CLI with local Ollama generation, selectable NVIDIA Nemotron 3.5 Decision routing, and a trained DistilBERT fallback. Laya runs in-process as a comparison. The evaluation uses a frozen 2,500-prompt manifest spanning math, multiple choice, and Python code.

On 500 matched validation prompts, Nemotron selected the small model 497 times and achieved 326/500 correct completions (65.2%). Always-medium achieved 402/500 (80.4%). The difference was −15.2 percentage points (95% paired group bootstrap interval −19.2 to −11.4 points). Nemotron made all 500 decisions successfully. Its tendency to choose the small tier explains why reliable inference and correct routing are separate measurements. The configured DistilBERT cascade also completed all 500 decisions and chose medium for each one. The CLI continues to offer Nemotron as a selectable policy. [Validation report](../evidence/release-router-validation-20261222.json)

![Correct completion rates for seven policies across 500 validation prompts](figures/routing-validation.png)

## System and experimental controls

The CLI filters eligible tiers before model selection. Nemotron scores those choices through the local Ollama process. An invalid reply, a failed call, or a configured confidence cutoff can send the same request to the DistilBERT fallback. The result identifies which policy produced the decision. The existing frontier input, request, token, and spend controls are separate from routing. All results in this report use local generation only. [Architecture](ARCHITECTURE.md)

The pinned manifest contains 1,100 GSM8K math tasks, 1,000 MMLU multiple-choice tasks, and 400 sanitized MBPP code tasks. The project splits are 1,500 train, 500 validation, and 500 held-out IDs. Prompt variants differing only in case or whitespace are grouped. The committed index contains IDs and hashes. The preparation command rebuilds the private prompts and references from pinned upstream snapshots. The original seed remains part of the manifest identity. [Dataset method](DAY2_DATASETS.md)

The comparison joined decisions to earlier independent generator outputs under the same 512-token generation cap, the same prompt IDs, and matched task templates. Math and multiple choice have task-specific answer extraction. Code is evaluated in a Docker sandbox. Each result contributes to the correct-completion denominator, with parse errors retained separately from binary scores. The documented MBPP correction was applied through a source-hash match. Because decisions and generation were measured at different times, reported decision latencies do not estimate end-to-end chat latency. [Comparison protocol](DECISIONS.md#local-release-routing-comparison--2026-12-22)

## Results

| Policy | Small selections | Correct / 500 | Decision p50 / p95 |
| --- | ---: | ---: | ---: |
| Always 7B | 0 | 402 | — |
| DistilBERT, target 0.90 | 0 | 402 | 10.8 / 11.5 ms |
| Laya choice | 1 | 402 | 85.1 / 137.1 ms |
| Seeded random, local tiers | 240 | 360 | — |
| Nemotron 3.5 Decision | 497 | 326 | 1,059.8 / 1,593.5 ms |
| Prompted 1.5B | 500 | 324 | 128.4 / 182.5 ms |
| Always 1.5B | 500 | 324 | — |

The release adoption rule required at least 10% small-tier selections and correct-completion rate within 3 percentage points of always-medium. Nemotron cleared the selection target and missed the quality margin. DistilBERT matched medium quality and missed the selection target. The configured default therefore stays on the trained DistilBERT cascade. [Raw aggregate and uncertainty intervals](../evidence/release-router-validation-20261222.json)

On the 420 prompts for which at least one local answer was correct, Nemotron's top-choice confidence had ECE 0.172 and Brier score 0.199 for agreement with the cheapest successful tier. For DistilBERT's separate per-generator correctness event, ECE was 0.052 for small on 481 binary-scored prompts and 0.035 for medium on 494. These events have different labels and denominators. [Calibration data and bins](../evidence/release-router-validation-20261222.json)

## Runtime evidence

On the Mac, Ollama 0.40.25 served the 8B NVFP4 Nemotron checkpoint through MLX. The CLI routed a short arithmetic question to `qwen2.5:1.5b` and returned 56. Ollama reported 7.1 GB for the loaded decision model and 1.2 GB for the loaded small generator, both at 100% GPU. A deliberate decision cutoff of 1.0 exercised the trained DistilBERT fallback on Apple MPS. [Mac smoke](../evidence/testing/release-20261222-nemotron-mac-smoke.txt)

The separate Colab T4 serving run used vLLM 0.33.0 and synthetic 256-input/128-output-token requests. The 1.5B model delivered 605.4 output tokens/s at concurrency 16, and the 7B AWQ model delivered 252.2 output tokens/s, with 440/440 requests completed across the measured workloads. The experiment measured serving with one configuration per model. [Colab raw summary](../evidence/colab/vllm-t4-20261205T041550Z/summary.json)

## Verification and semantic reuse

A separate 12-case pilot used real MiniLM embeddings, FAISS cosine retrieval, Laya verification, and local Ollama generation. It compared a disabled cache, similarity-only reuse, and verified reuse on the same short questions, including paraphrases, answer-changing near misses, and unrelated prompts. The seeds were hand-authored reference pairs.

| Cache mode | Reused | Wrong cached answers | Correct answers / 12 |
| --- | ---: | ---: | ---: |
| Disabled | 0 | 0 | 10 |
| Similarity only | 4 | 2 | 9 |
| Verified | 2 | 0 | 11 |

Verified reuse retained the two retrieved paraphrases and rejected two near misses with cosine similarity above 0.84. Median latency across all queries was 103.1 ms with verification and 88.1 ms with the cache disabled. In the separate verification cascade, the models returned eight correct accepted answers, one wrong accepted answer, and no accepted answer for three prompts. The pilot used fixed 0.75 retrieval and 0.50 verification cutoffs. These sample sizes support an observed failure example and a live integration check. Threshold calibration and accuracy on realistic workloads still need larger comparisons. [Pilot evidence](../evidence/release-execution-pilot-20261222.json)

## Remaining measurements

The report currently covers development validation. The approved local audit passed with two training exclusions and full classified validation coverage. The frozen held-out run is in progress. Frontier answer quality and provider spend require an independently authorized paid run. The controlled NVIDIA scheduling comparison still needs a run on its separate target. [Engineering status](STATUS.md)

Earlier HTTP gateway and deployment findings remain available in the [historical Day 6 draft](DAY6_TECHNICAL_REPORT_DRAFT.md).

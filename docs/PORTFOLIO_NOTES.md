# Portfolio notes

## Résumé bullets

- Built an Apple Silicon LLM routing CLI with NVIDIA Nemotron decision inference and a trained DistilBERT fallback. Compared seven policies on 500 matched validation prompts from a reproducible 2,500-prompt math, multiple-choice, and code benchmark. [Technical report](TECHNICAL_REPORT.md)
- Measured Qwen 2.5 serving on a Colab Tesla T4 using vLLM 0.33.0. The 1.5B model reached 605 output tokens/s at 16 concurrent requests on a fixed synthetic workload. [Serving results](../evidence/colab/vllm-t4-20261205T041550Z/summary.json)

## Interview examples

**A decision model can be operationally reliable and still select the wrong tier.** Nemotron returned 500/500 valid decisions and sent 497 prompts to the 1.5B model. It achieved 65.2% correct completions, compared with 80.4% for always-medium. This motivated keeping the trained DistilBERT cascade as the default. The decision only measures one stage of the request, so the report keeps routing latency separate from generation. [Validation data](../evidence/release-router-validation-20261222.json)

**A name change can break research reproducibility.** Changing the project name had changed the literal used to rank source groups. A fresh rebuild differed from the existing index in the selection or split of 4,142 prompt IDs. The original seed restored the private manifest and committed index byte for byte. That seed is now protected by a regression check. [Build and reproduction evidence](../evidence/testing/release-20261222-clean-clone.txt)

**Similarity alone can reuse the wrong answer.** On 12 hand-authored cache cases, similarity-only reuse accepted four answers and two were wrong for the query. The verified mode rejected both near misses and reused two correct paraphrases. This is a small development pilot, with no production savings estimate. [Cache pilot](../evidence/release-execution-pilot-20261222.json)

Only use GPU throughput claims with their hardware and workload. Treat earlier HTTP availability, Docker/kind, and Jev records as historical research. [Historical technical draft](DAY6_TECHNICAL_REPORT_DRAFT.md)

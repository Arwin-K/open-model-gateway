# Feature status

| Component | Evidence available | Current status |
| --- | --- | --- |
| Terminal chat and local Ollama | Explicit generation, Nemotron choice, automatic dispatch, and a trained DistilBERT fallback ran on the Mac | Supported CLI workflow. [Smoke output](../evidence/testing/release-20261222-nemotron-mac-smoke.txt) |
| Routing and calibration | Nemotron, DistilBERT, Laya, prompted small, fixed tiers, and local seeded random compared on 500 matched prompts. Calibration uses policy-specific events | DistilBERT stays the default. Nemotron is selectable. [Validation report](../evidence/release-router-validation-20261222.json) |
| Benchmark manifest | All 2,500 pinned IDs and the private manifest reproduced byte for byte from the source snapshots | 1,500 train, 500 validation, and 500 held-out IDs. [Dataset method](DAY2_DATASETS.md) |
| Held-out evaluation | The local freeze audit passed after two approved training exclusions | The frozen run is in progress. [Freeze audit](../evidence/release-local-freeze-audit-20261222.json) |
| Verification cascade | Real Laya verification and Ollama generation on 12 development cases | Eight correct accepted responses, one wrong accepted response, and three requests with no accepted answer. No deployment threshold selected. [Pilot evidence](../evidence/release-execution-pilot-20261222.json) |
| Semantic cache | Real MiniLM embeddings, FAISS retrieval, and Laya applicability checks on the same 12 cases | Similarity-only reuse returned two wrong cached answers. Verified reuse returned zero wrong cached answers among two reuses. [Pilot evidence](../evidence/release-execution-pilot-20261222.json) |
| Colab serving and training | T4 throughput measurements for two Qwen 2.5 variants and an earlier everyday DistilBERT training run | The one-factor NVIDIA scheduling notebook is prepared. A new free-GPU result is pending. [Colab workflows](../notebooks/README.md) |
| Frontier | Credentials, rates, and request/token/USD admission exercised offline | Paid execution remains opt-in. No paid call was used in the release comparisons. |
| Packaging and CI | Clean macOS checkout built and installed the wheel. The installed preparation command reproduced the benchmark manifests | GitHub Actions covers source verification, the locked suite, package build, and a clean-wheel smoke job. [Install evidence](../evidence/testing/release-20261222-clean-clone.txt) |

Earlier HTTP gateway deployment, Jev research, and load experiments are recorded in the [historical Day 6 report](DAY6_TECHNICAL_REPORT_DRAFT.md).

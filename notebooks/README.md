# Colab notebooks

Three notebooks remain. Each runs on a Colab GPU runtime that you choose; none is a service the CLI depends on.

| Notebook | Purpose | Status |
|---|---|---|
| `everyday_colab.ipynb` | Grade everyday answers with phi4 and retrain the DistilBERT router | Ran on a T4, 2026-12-03 |
| `vllm_t4_benchmark.ipynb` | Measure vLLM serving throughput and latency for Qwen 2.5 | Ran on a T4, 2026-12-04 |
| `day6_nvidia.ipynb` | Day 6 vLLM baseline-versus-candidate optimization and Nsight profile | Not run |

Two older notebooks were removed on 2026-12-05 and stay in Git history:
- `day1_vllm.ipynb` was a two-request vLLM smoke test, superseded by `vllm_t4_benchmark.ipynb` (last version in `eea0770`).
- `day3_distilbert.ipynb` trained on the retired three-tier recorded-cost labels, which never existed; `everyday_colab.ipynb` replaced it (last version in `55cd57a`).

`colab_preflight.py` still prints the Colab host's Python, GPU and CUDA versions.

## Everyday router: grading and retraining on Colab

`everyday_colab.ipynb` is the Colab half of the everyday-router split described in `docs/EVERYDAY_ROUTER_DATA.md`. The Mac answers every prompt with both local models (`make everyday-answers`) and packs a SHA-256-indexed bundle (`make everyday-colab-bundle`). The bundle contains committed scripts, the manifest, answers, Mac pilot grades and benchmark train inputs. The notebook then does the following:
- verifies the bundle;
- installs the Mac's Ollama version and refuses a judge whose digest differs from the Mac's;
- checks Mac-versus-Colab judge agreement against the pre-registered gate;
- grades every answer (resumable from Drive) and writes labels, with the test split in its own file;
- retrains DistilBERT on CUDA;
- returns a hashed results zip.

Import it with `make everyday-colab-import RESULTS=<zip>`, then run `make export-everyday-router` and `make everyday-router-eval`. Ollama stays on loopback inside the runtime. The notebook does not provision compute or call paid services.

For the resumed cap experiment, use `scripts/everyday_colab.py pack --cap-run cap1024-20261205 --development-only` with the normal training inputs and `--ollama-url` set to the preserved 0.40.16 loopback instance. The bundle includes no held-out prompts, answers, or grades. The notebook uses the first 30 supplied development prompts for its 54-of-60 agreement gate.

## vLLM throughput and latency on a Colab T4

`vllm_t4_benchmark.ipynb` is a self-contained measurement run, needing no source upload, for one question: how fast does vLLM serve Qwen 2.5 on the GPU Colab assigns? A free T4 is enough.
- **Server:** vLLM 0.33.0, pinned; its install docs list compute capability 7.5+ (T4) as supported. It runs on loopback in float16, with the Hugging Face model revision pinned at run time.
- **Benchmark:** vLLM's own `vllm bench serve` measures two workloads, using random 256-token prompts with exactly 128 output tokens (`--ignore-eos`):
  - throughput: 200 requests, 16 at a time;
  - single-request latency: 20 requests, one at a time.
- **Models:** `Qwen/Qwen2.5-1.5B-Instruct`, then optionally `Qwen/Qwen2.5-7B-Instruct-AWQ`. The float16 7B does not fit a T4. A failed 7B run is recorded and does not discard the 1.5B result.
- **Output:** a zip with `summary.json`, every raw vLLM result JSON, the benchmark and server logs, and the GPU and package versions.

Run it with Runtime → Change runtime type → **T4 GPU**, then **Run all**. Its first run is in `evidence/colab/vllm-t4-20261205T041550Z/` and `docs/EXPERIMENTS.md`.

## Day 6 NVIDIA optimization

`day6_nvidia.ipynb` needs a source archive. From a committed revision, package the code and serving configuration:

```bash
git archive --format=zip -o source.zip HEAD pyproject.toml README.md LICENSE src config/day6-serving-example.json
shasum -a 256 source.zip
git rev-parse HEAD
```

Enter the archive SHA-256 and the full revision (`SOURCE_REVISION`) in the notebook, then upload the zip. The notebook uses vLLM 0.33.0, the version observed in the existing Colab T4 throughput run. It generates synthetic serving prompts, records three pilot baselines, changes only the batch token budget, and then runs three alternating baseline/candidate pairs on loopback. If Nsight Systems is available, it attempts a separate diagnostic trace of the server. Export the run directory as a zip, including partial evidence if a stage fails. [Experiment protocol](../docs/DAY6_PROTOCOL.md).

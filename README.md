# Where Should an Agent Think? — code and data

Benchmark scripts, simulation code, measured timings, result files and figures for the book chapter

> Sneha, P. D. Singh and N. Kaur, "Placement of Agentic AI Components Across the Edge–Fog–Cloud Continuum," in *Agentic AI: Architectures, Applications and Governance*, Bentham Science.

The chapter measures prefill and decode rates of 4-bit Qwen2.5 models (0.5B and 1.5B) on a two-core CPU and feeds them, together with token counts from the public Azure LLM inference traces, into a trace-driven simulation of multi-step agent episodes under five edge/fog/cloud placement strategies.

## Repository layout

```
src/bench_edge.py              edge inference benchmark (Section 7.1, Fig. 2)
src/sim_placement.py           trace-driven placement simulation (Sections 6-8, Table 4, Figs. 3-4)
src/make_figures.py            recreates Figs. 1-4 (RGB PNG + CMYK TIFF, 300 dpi)
src/verify_chapter_numbers.py  checks 68 values printed in the chapter against results/
scripts/download_inputs.py     downloads and SHA-256-checks the traces and model weights
results/edge_bench.json        measured timings (5 repetitions per configuration)
results/bench.log              console output of the benchmark run
results/sim_results.json       all simulation outputs, including the parameters used
figures/                       Figs. 1-4 as used in the chapter
data/, models/                 empty; the public inputs are downloaded here (not redistributed)
```

## Quick start

Python 3.12 or 3.13.

```bash
pip install -r requirements.txt

# 1. Check the committed results against the numbers in the chapter (no downloads needed)
python src/verify_chapter_numbers.py

# 2. Recreate the figures from the committed results
python src/make_figures.py

# 3. Re-run the simulation (about one second) and check it again
python scripts/download_inputs.py
python src/sim_placement.py --out results/sim_results_rerun.json
python src/verify_chapter_numbers.py --sim results/sim_results_rerun.json
```

To repeat the edge measurements (several minutes per model on two cores):

```bash
CMAKE_ARGS="-DGGML_NATIVE=OFF" pip install -r requirements-bench.txt --no-cache-dir
python scripts/download_inputs.py --models
python src/bench_edge.py | tee results/bench.log      # overwrites results/edge_bench.json
```

Timings depend on hardware, so a new benchmark run will not match `edge_bench.json` exactly. The simulation reads whichever `edge_bench.json` is present.

## Mapping to the chapter

| Chapter item | Produced by | Data |
| --- | --- | --- |
| Section 7.1, Section 8.1, Fig. 2 | `bench_edge.py` | `results/edge_bench.json`, `results/bench.log` |
| Table 3 (parameters) | `PARAMS` in `sim_placement.py` | stored again in `sim_results.json["params"]` |
| Table 4 | `sim_placement.py` | `main` (all columns except the last), `outage` (last column) |
| Fig. 3, Section 8.4 | `sim_placement.py` | `steps` (K = 1, 2, 4, 6, 8, 12, 16) |
| Fig. 4 | `sim_placement.py` | `rtt` (20, 50, 80, 150, 300 ms) |
| Edge-only with the 0.5B model | `sim_placement.py` | `sens` |
| Prefix-caching ablation | `sim_placement.py` | `nocache` |
| ±50% fog/cloud rate sensitivity | `sim_placement.py` | `rate_sens` (factors 0.5, 1.0, 1.5) |
| Fig. 1 (reference architecture) | `make_figures.py` | schematic, no data |

Each entry in `sim_results.json` reports `p50`, `p95` and `mean` episode latency (s), `miss10` and `miss20` (% of episodes over 10 s and 20 s), `exposed_tokens` (mean sensitive observation tokens sent to the cloud), `cloud_tokens` (mean tokens processed in the cloud) and `fail_outage` (% of episodes that needed an unavailable cloud call).

## Experimental details

**Edge benchmark.** llama-cpp-python 0.3.38, generic build (`GGML_NATIVE=OFF`), 2 threads, `n_ctx` 4096, prompts of 128, 512, 1,024 and 2,048 tokens, 64 generated tokens, temperature 0, one warm-up run and five measured repetitions per configuration. Time to first token is the prefill time; decode rate is computed from the remaining tokens. Hardware: Linux container, 2 vCPUs (Intel Xeon @ 2.10 GHz), 7 GB RAM, no GPU, Python 3.13.

**Models.** `Qwen/Qwen2.5-0.5B-Instruct-GGUF` and `Qwen/Qwen2.5-1.5B-Instruct-GGUF`, file `*-q4_k_m.gguf` (Apache-2.0). SHA-256 hashes are in `models/README.md`.

**Traces.** Azure LLM inference traces 2023 (conversation: 19,366 requests; code: 8,819 requests), from https://github.com/Azure/AzurePublicDataset, accessed 1 Dec 2026. SHA-256 hashes are in `data/README.md`. The traces are not redistributed here; check the Azure Public Dataset licence before doing so.

**Simulation.** Random seed 42, 2,000 episodes per configuration, all strategies evaluated on the same sampled episodes. Edge rates are measured. **Fog and cloud rates, network delays, serving overheads and tool parameters are assumptions**, listed in `PARAMS` and varied in the sensitivity analyses. The mapping of general LLM trace token counts to agent steps is also an assumption (Section 7.2 of the chapter).

## Provenance of the code

The scripts are those used to produce the chapter's results. For this repository only file handling was changed: paths are now relative to the repository root, the simulation takes `--conv/--code/--bench/--out` arguments, figure files are written under their final names together with the CMYK TIFFs, and an unused conditional branch was removed from the benchmark loop. The modelling and measurement code is unchanged. This was checked as follows:

- `sim_placement.py`: the original and the repository version were run on the same synthetic traces and produced byte-identical `sim_results.json` and console output.
- `make_figures.py`: regenerating the figures from the committed results gives files that are pixel-identical to those in `figures/` (with the package versions in `requirements.txt`).
- `bench_edge.py`: not re-run (hardware-dependent); the diff is limited to file paths and the removed branch.


## Licence

Code: MIT (see `LICENSE`). Result files (`results/`): CC BY 4.0. Figures: as agreed with the publisher. Third-party inputs (Azure traces, Qwen2.5 weights) remain under their own licences and are not included.

## Citation

See `CITATION.cff`, or cite the chapter above.

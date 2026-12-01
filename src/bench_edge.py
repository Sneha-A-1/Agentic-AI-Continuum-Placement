"""Measure prefill (time-to-first-token) and decode throughput of small quantised
LLMs on this 2-vCPU machine (edge-class proxy). Chapter 1 experiment."""
import json, time, sys, statistics, platform
from pathlib import Path
from llama_cpp import Llama
ROOT = Path(__file__).resolve().parent.parent  # repository root
MODELS = {"Qwen2.5-0.5B-Instruct Q4_K_M": str(ROOT / "models/qwen2.5-0.5b-instruct-q4_k_m.gguf"),
          "Qwen2.5-1.5B-Instruct Q4_K_M": str(ROOT / "models/qwen2.5-1.5b-instruct-q4_k_m.gguf")}
CTX = [128, 512, 1024, 2048]; GEN = 64; REPS = 5
base = ("The patient monitoring agent receives vital signs from a wearable sensor, "
        "retrieves the care plan, and decides whether to alert a clinician. ") * 400
out = {"platform": platform.platform(), "python": platform.python_version(), "results": []}
for name, path in MODELS.items():
    llm = Llama(model_path=path, n_ctx=4096, n_threads=2, seed=0, verbose=False)
    toks = llm.tokenize(base.encode())
    for n in CTX:
        prompt = llm.detokenize(toks[:n]).decode(errors="ignore")
        ttfts, decs = [], []
        for r in range(REPS + 1):
            llm.reset()
            t0 = time.perf_counter(); first = None; ntok = 0
            for ch in llm.create_completion(prompt, max_tokens=GEN, temperature=0.0, stream=True):
                ntok += 1
                if first is None: first = time.perf_counter()
            t1 = time.perf_counter()
            if r == 0: continue  # warm-up
            ttfts.append(first - t0); decs.append((ntok - 1) / (t1 - first) if ntok > 1 else float("nan"))
        rec = {"model": name, "prompt_tokens": n, "gen_tokens_max": GEN, "reps": REPS,
               "ttft_s_mean": statistics.mean(ttfts), "ttft_s_sd": statistics.stdev(ttfts),
               "prefill_tok_per_s": n / statistics.mean(ttfts),
               "decode_tok_per_s_mean": statistics.mean(decs), "decode_tok_per_s_sd": statistics.stdev(decs)}
        out["results"].append(rec); print(json.dumps(rec), flush=True)
    del llm
json.dump(out, open(ROOT / "results/edge_bench.json", "w"), indent=1)

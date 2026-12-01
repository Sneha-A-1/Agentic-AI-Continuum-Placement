"""Check that the numbers printed in Chapter 1 (Sections 7-8, Tables 3-4) match the
result files in results/. Each value is compared at the precision it is printed with.

    python src/verify_chapter_numbers.py                          # committed results
    python src/verify_chapter_numbers.py --sim my_rerun.json      # a fresh simulation run
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--bench", default=ROOT / "results/edge_bench.json")
ap.add_argument("--sim", default=ROOT / "results/sim_results.json")
args = ap.parse_args()
E = json.load(open(args.bench))["results"]
S = json.load(open(args.sim))

def edge(model, n, key):
    return next(r[key] for r in E if r["model"].startswith(model) and r["prompt_tokens"] == n)

def sim(section, strategy, key, **match):
    rows = [r for r in S[section] if r["strategy"] == strategy and all(r.get(k) == v for k, v in match.items())]
    assert len(rows) == 1, (section, strategy, match)
    return rows[0][key]

checks = []  # (where in chapter, printed value, decimals, computed value)
def c(where, printed, decimals, value): checks.append((where, printed, decimals, value))

# Section 8.1 / Fig. 2 (measured)
c("8.1 TTFT 0.5B @2048 (s)", 31.6, 1, edge("Qwen2.5-0.5B", 2048, "ttft_s_mean"))
c("8.1 TTFT SD 0.5B @2048", 1.8, 1, edge("Qwen2.5-0.5B", 2048, "ttft_s_sd"))
c("8.1 TTFT 1.5B @2048 (s)", 51.0, 1, edge("Qwen2.5-1.5B", 2048, "ttft_s_mean"))
c("8.1 TTFT SD 1.5B @2048", 4.8, 1, edge("Qwen2.5-1.5B", 2048, "ttft_s_sd"))
c("8.1 prefill 0.5B @2048 (tok/s)", 65, 0, edge("Qwen2.5-0.5B", 2048, "prefill_tok_per_s"))
c("8.1 prefill 1.5B @2048 (tok/s)", 40, 0, edge("Qwen2.5-1.5B", 2048, "prefill_tok_per_s"))
dec15 = [edge("Qwen2.5-1.5B", n, "decode_tok_per_s_mean") for n in (128, 512, 1024, 2048)]
c("Table 3 edge decode mean 1.5B", 8.0, 1, sum(dec15) / 4)
c("Table 3 edge prefill min 1.5B", 40.2, 1, min(edge("Qwen2.5-1.5B", n, "prefill_tok_per_s") for n in (128, 512, 1024, 2048)))
c("Table 3 edge prefill max 1.5B", 45.4, 1, max(edge("Qwen2.5-1.5B", n, "prefill_tok_per_s") for n in (128, 512, 1024, 2048)))

# Table 4 (main run; outage column from the outage run)
T4 = {"Cloud-only": (9.25, 16.07, 44.9, 1.2, 610, 2165, 4.9),
      "Fog-only": (10.76, 22.19, 54.6, 8.6, 0, 0, 0.0),
      "Edge-only": (84.66, 138.36, 100.0, 100.0, 0, 0, 0.0),
      "Plan-cloud/execute-fog": (11.15, 22.64, 57.7, 9.6, 0, 973, 4.9),
      "Privacy-constrained adaptive": (11.11, 22.43, 58.1, 9.9, 0, 945, 0.0)}
for s, v in T4.items():
    for (key, dec), p in zip([("p50", 2), ("p95", 2), ("miss10", 1), ("miss20", 1), ("exposed_tokens", 0), ("cloud_tokens", 0)], v[:6]):
        c(f"Table 4 {s} {key}", p, dec, sim("main", s, key))
    c(f"Table 4 {s} fail_outage", v[6], 1, sim("outage", s, "fail_outage"))
c("8.2 adaptive cloud-token reduction vs cloud-only (%)", 56, 0,
  100 * (1 - sim("main", "Privacy-constrained adaptive", "cloud_tokens") / sim("main", "Cloud-only", "cloud_tokens")))
c("8.1 edge-only median 0.5B (s)", 42.9, 1, sim("sens", "Edge-only", "p50"))

# Section 8.3 / Fig. 3 (steps)
c("8.3 cloud-only median K=1", 2.9, 1, sim("steps", "Cloud-only", "p50", K=1))
c("8.3 cloud-only median K=16", 21.9, 1, sim("steps", "Cloud-only", "p50", K=16))
c("8.3 cloud-only slope (s/step)", 1.3, 1, (sim("steps", "Cloud-only", "p50", K=16) - sim("steps", "Cloud-only", "p50", K=1)) / 15)
c("8.3 cloud-only >20 s K=12 (%)", 24.7, 1, sim("steps", "Cloud-only", "miss20", K=12))
c("8.3 fog-only >20 s K=12 (%)", 45.6, 1, sim("steps", "Fog-only", "miss20", K=12))
c("8.3 cloud-only >20 s K=16 (%)", 66.1, 1, sim("steps", "Cloud-only", "miss20", K=16))
c("8.3 fog-only >20 s K=16 (%)", 66.3, 1, sim("steps", "Fog-only", "miss20", K=16))

# Section 8.3 / Fig. 4 (RTT)
c("8.3 cloud-only median RTT 20 ms", 8.70, 2, sim("rtt", "Cloud-only", "p50", rtt_cloud=0.02))
c("8.3 cloud-only median RTT 300 ms", 11.36, 2, sim("rtt", "Cloud-only", "p50", rtt_cloud=0.3))
c("8.3 fog-only median RTT 300 ms", 11.13, 2, sim("rtt", "Fog-only", "p50", rtt_cloud=0.3))
c("8.3 adaptive cloud tokens RTT 20 ms", 964, 0, sim("rtt", "Privacy-constrained adaptive", "cloud_tokens", rtt_cloud=0.02))
c("8.3 adaptive cloud tokens RTT 300 ms", 682, 0, sim("rtt", "Privacy-constrained adaptive", "cloud_tokens", rtt_cloud=0.3))

# Section 8.3, caching and capacity
c("8.3 no-cache fog-only median", 16.45, 2, sim("nocache", "Fog-only", "p50"))
c("8.3 no-cache fog-only >20 s (%)", 31.5, 1, sim("nocache", "Fog-only", "miss20"))
c("8.3 no-cache cloud-only tokens", 9032, 0, sim("nocache", "Cloud-only", "cloud_tokens"))
c("8.3 no-cache edge-only median", 247, 0, sim("nocache", "Edge-only", "p50"))
c("8.3 rate x0.5 cloud-only median", 14.4, 1, sim("rate_sens", "Cloud-only", "p50", rate_factor=0.5))
c("8.3 rate x0.5 fog-only median", 20.1, 1, sim("rate_sens", "Fog-only", "p50", rate_factor=0.5))
c("8.3 rate x1.5 cloud-only median (~7.6)", 7.6, 1, sim("rate_sens", "Cloud-only", "p50", rate_factor=1.5))
c("8.3 rate x1.5 fog-only median (~7.6)", 7.6, 1, sim("rate_sens", "Fog-only", "p50", rate_factor=1.5))

# Section 8.4, worked example
c("8.4 cloud-only p95 K=4", 13.2, 1, sim("steps", "Cloud-only", "p95", K=4))
c("8.4 cloud-only >20 s K=8 (%)", 3.4, 1, sim("steps", "Cloud-only", "miss20", K=8))

bad = 0
for where, printed, dec, value in checks:
    ok = round(value, dec) == round(printed, dec)
    bad += not ok
    print(f"{'OK  ' if ok else 'DIFF'} {where:52s} chapter={printed:<9} file={value:.4f}")
print(f"\n{len(checks) - bad}/{len(checks)} values match.")
sys.exit(1 if bad else 0)

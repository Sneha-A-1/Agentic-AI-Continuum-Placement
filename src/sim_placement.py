"""Trace-driven simulation of multi-step agent episodes under alternative
edge/fog/cloud placement strategies (Chapter 1).  Token counts are sampled from
the public Azure LLM inference traces (2023); edge inference rates are measured
on this machine (edge_bench.json); fog/cloud rates, network delays and tool
parameters are ASSUMPTIONS stated in PARAMS and varied in sensitivity analyses."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
RNG_SEED = 42
ROOT = Path(__file__).resolve().parent.parent  # repository root
conv = code = bench = None   # filled by load_inputs()

def load_inputs(conv_csv, code_csv, bench_json):
    global conv, code, bench
    conv = pd.read_csv(conv_csv); code = pd.read_csv(code_csv)
    bench = json.load(open(bench_json))["results"]
def edge_rates(model):
    r = [x for x in bench if x["model"].startswith(model)]
    # prefill rate as a function of context: interpolate measured points
    ctx = np.array([x["prompt_tokens"] for x in r]); pre = np.array([x["prefill_tok_per_s"] for x in r])
    dec = np.mean([x["decode_tok_per_s_mean"] for x in r])
    return ctx, pre, dec
PARAMS = dict(
    fog=dict(prefill=1500.0, decode=35.0, overhead_med=0.05, rtt=0.005),     # assumed on-prem GPU node, 7-8B model
    cloud=dict(prefill=4000.0, decode=60.0, overhead_med=0.35, rtt=0.080),   # assumed hosted frontier-class API
    overhead_sigma=0.5, obs_tokens=(50, 300), tool_exec=(0.05, 0.30), p_cloud_tool=0.3,
    ctx_cap=4096, prefix_cache=True)

def sample_episodes(n, K, rng):
    C0 = np.minimum(conv.ContextTokens.sample(n, replace=True, random_state=rng.integers(1e9)).to_numpy(), PARAMS["ctx_cap"] // 2)
    Gmid = code.GeneratedTokens.sample(n * K, replace=True, random_state=rng.integers(1e9)).to_numpy().reshape(n, K)
    Gfin = conv.GeneratedTokens.sample(n, replace=True, random_state=rng.integers(1e9)).to_numpy()
    G = np.clip(Gmid, 8, 512).astype(float); G[:, -1] = np.clip(Gfin, 8, 1000)
    O = rng.integers(*PARAMS["obs_tokens"], size=(n, K)).astype(float)
    tool_cloud = rng.random((n, K)) < PARAMS["p_cloud_tool"]
    texec = rng.uniform(*PARAMS["tool_exec"], size=(n, K))
    sensitive = ~tool_cloud            # observations from local tools/sensors are treated as sensitive
    return C0.astype(float), G, O, tool_cloud, texec, sensitive

def llm_time(tier, new_tokens, ctx_total, gen, rng, edge_model, rtt_cloud):
    if tier == "edge":
        ctx, pre, dec = edge_rates(edge_model)
        p = np.interp(ctx_total, ctx, pre)          # context-dependent measured prefill rate
        return new_tokens / p + gen / dec
    P = PARAMS[tier]; rtt = rtt_cloud if tier == "cloud" else P["rtt"]
    ovh = P["overhead_med"] * np.exp(PARAMS["overhead_sigma"] * rng.standard_normal(np.shape(gen)))
    return rtt + ovh + new_tokens / P["prefill"] + gen / P["decode"]

def tool_rtt(tier, tool_cloud, rtt_cloud):
    # tool hosted either locally (edge site) or in the cloud
    if tier == "cloud": return np.where(tool_cloud, 0.002, rtt_cloud)
    if tier == "fog":   return np.where(tool_cloud, rtt_cloud, PARAMS["fog"]["rtt"])
    return np.where(tool_cloud, rtt_cloud, 0.001)

STRATEGIES = ["Cloud-only", "Fog-only", "Edge-only", "Plan-cloud/execute-fog", "Privacy-constrained adaptive"]
def run(strategy, n=2000, K=6, rtt_cloud=0.080, edge_model="Qwen2.5-1.5B", seed=RNG_SEED, cloud_outage=0.0):
    rng = np.random.default_rng(seed)
    C0, G, O, tool_cloud, texec, sens = sample_episodes(n, K, rng)
    T = np.zeros(n); exposed = np.zeros(n); cloud_tokens = np.zeros(n); failed = np.zeros(n, bool)
    ctx = C0.copy(); cached = {t: np.zeros(n) for t in ("edge", "fog", "cloud")}
    outage = rng.random(n) < cloud_outage
    sctx = np.zeros(n); cached_s = np.zeros(n)
    for k in range(K):
        if strategy == "Cloud-only": tier = np.full(n, "cloud", object)
        elif strategy == "Fog-only": tier = np.full(n, "fog", object)
        elif strategy == "Edge-only": tier = np.full(n, "edge", object)
        elif strategy == "Plan-cloud/execute-fog": tier = np.full(n, "cloud" if k == 0 else "fog", object)
        else:  # privacy-constrained adaptive: never send sensitive context to cloud after it is observed;
               # otherwise pick the tier with the lower expected step latency
            prior_sensitive = sens[:, :k].any(axis=1) if k > 0 else np.zeros(n, bool)
            exp = {}
            for t in ("fog", "cloud"):
                newt = ctx - cached[t] if PARAMS["prefix_cache"] else ctx
                P = PARAMS[t]; rtt = rtt_cloud if t == "cloud" else P["rtt"]
                exp[t] = rtt + P["overhead_med"] * np.exp(PARAMS["overhead_sigma"] ** 2 / 2) + newt / P["prefill"] + G[:, k] / P["decode"]
            tier = np.where(prior_sensitive | outage, "fog", np.where(exp["cloud"] < exp["fog"], "cloud", "fog")).astype(object)
        step = np.zeros(n)
        for t in ("edge", "fog", "cloud"):
            m = tier == t
            if not m.any(): continue
            newt = (ctx[m] - cached[t][m]) if PARAMS["prefix_cache"] else ctx[m]
            step[m] = llm_time(t, newt, ctx[m], G[m, k], rng, edge_model, rtt_cloud)
            if t == "cloud":
                cloud_tokens[m] += newt + G[m, k]                 # tokens processed by the cloud tier
                exposed[m] += sctx[m] - cached_s[m]               # sensitive observation tokens newly sent
                cached_s[m] = sctx[m]
                failed[m & outage] = True
            cached[t][m] = ctx[m] + G[m, k]
        T += step
        if k < K - 1:   # tool call after every non-final step
            for t in ("edge", "fog", "cloud"):
                m = tier == t
                T[m] += tool_rtt(t, tool_cloud[m, k], rtt_cloud) + texec[m, k]
            ctx = ctx + G[:, k] + O[:, k]
            sctx = sctx + O[:, k] * sens[:, k]
    return dict(strategy=strategy, K=K, rtt_cloud=rtt_cloud, edge_model=edge_model, n=n,
                p50=float(np.median(T)), p95=float(np.percentile(T, 95)), mean=float(T.mean()),
                miss10=float((T > 10).mean() * 100), miss20=float((T > 20).mean() * 100),
                exposed_tokens=float(exposed.mean()), cloud_tokens=float(cloud_tokens.mean()),
                fail_outage=float(failed.mean() * 100))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Chapter 1 placement simulation")
    ap.add_argument("--conv", default=ROOT / "data/AzureLLMInferenceTrace_conv.csv")
    ap.add_argument("--code", default=ROOT / "data/AzureLLMInferenceTrace_code.csv")
    ap.add_argument("--bench", default=ROOT / "results/edge_bench.json")
    ap.add_argument("--out", default=ROOT / "results/sim_results.json")
    args = ap.parse_args()
    load_inputs(args.conv, args.code, args.bench)
    out = {"params": PARAMS, "seed": RNG_SEED, "main": [], "steps": [], "rtt": [], "sens": [], "outage": [], "nocache": []}
    for s in STRATEGIES: out["main"].append(run(s))
    for K in (1, 2, 4, 6, 8, 12, 16):
        for s in STRATEGIES: out["steps"].append(run(s, K=K))
    for r in (0.02, 0.05, 0.08, 0.15, 0.3):
        for s in STRATEGIES: out["rtt"].append(run(s, rtt_cloud=r))
    for s in STRATEGIES: out["sens"].append(run(s, edge_model="Qwen2.5-0.5B"))
    for s in STRATEGIES: out["outage"].append(run(s, cloud_outage=0.05))
    PARAMS["prefix_cache"] = False
    for s in STRATEGIES: out["nocache"].append(run(s))
    PARAMS["prefix_cache"] = True
    # fog/cloud rate sensitivity (+/-50%)
    out["rate_sens"] = []
    for f in (0.5, 1.0, 1.5):
        saved = json.loads(json.dumps(PARAMS))
        for t in ("fog", "cloud"): PARAMS[t]["prefill"] *= f; PARAMS[t]["decode"] *= f
        for s in ["Cloud-only", "Fog-only", "Plan-cloud/execute-fog", "Privacy-constrained adaptive"]:
            r = run(s); r["rate_factor"] = f; out["rate_sens"].append(r)
        PARAMS.update(saved)
    json.dump(out, open(args.out, "w"), indent=1)
    for sect in ("main", "sens", "outage", "nocache"):
        print("==", sect)
        for r in out[sect]: print(f"{r['strategy']:30s} p50={r['p50']:6.2f}s p95={r['p95']:6.2f}s miss10={r['miss10']:5.1f}% miss20={r['miss20']:5.1f}% exposed={r['exposed_tokens']:7.0f} cloudTok={r['cloud_tokens']:7.0f} fail={r['fail_outage']:.1f}%")

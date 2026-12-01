"""Recreate Figs. 1-4 of Chapter 1 from results/*.json (Fig. 1 is a schematic)."""
import json
from pathlib import Path
import numpy as np, matplotlib
from PIL import Image
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]; TXT, SEC, GRID = "#191919", "#666666", "#e6e6e6"
ROOT = Path(__file__).resolve().parent.parent  # repository root
RES, FIG = ROOT / "results", ROOT / "figures"; FIG.mkdir(exist_ok=True)
E = json.load(open(RES / "edge_bench.json"))["results"]; S = json.load(open(RES / "sim_results.json"))

def save(fig, stem):
    """Write the RGB PNG (300 dpi) and an LZW-compressed CMYK TIFF (300 dpi) for the publisher."""
    png = FIG / f"{stem}_RGB_300dpi.png"
    fig.savefig(png, dpi=300); plt.close(fig)
    im = Image.open(png).convert("RGBA")
    flat = Image.new("RGB", im.size, "white"); flat.paste(im, mask=im.split()[3])
    flat.convert("CMYK").save(FIG / f"{stem}_CMYK_300dpi.tif", compression="tiff_lzw", dpi=(300, 300))
# Fig edge measurements
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.8), dpi=300)
for i, m in enumerate(["Qwen2.5-0.5B", "Qwen2.5-1.5B"]):
    r = [x for x in E if x["model"].startswith(m)]
    n = [x["prompt_tokens"] for x in r]
    axs[0].errorbar(n, [x["ttft_s_mean"] for x in r], yerr=[x["ttft_s_sd"] for x in r], color=C[i], marker="o", ms=5, lw=2, capsize=3, label=m + " (Q4_K_M)")
    axs[1].errorbar(n, [x["decode_tok_per_s_mean"] for x in r], yerr=[x["decode_tok_per_s_sd"] for x in r], color=C[i], marker="o", ms=5, lw=2, capsize=3, label=m)
axs[0].set_xlabel("Prompt length (tokens)"); axs[0].set_ylabel("Time to first token (s)"); axs[0].set_title("(a) Prefill latency", loc="left", fontsize=9)
axs[1].set_xlabel("Prompt length (tokens)"); axs[1].set_ylabel("Decode rate (tokens/s)"); axs[1].set_title("(b) Decode throughput", loc="left", fontsize=9); axs[1].set_ylim(0, 24)
for a in axs: a.grid(color=GRID, lw=0.6); a.set_axisbelow(True); a.set_xticks([128, 512, 1024, 2048])
axs[0].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); save(fig, "Fig2_ch1_edge")
# Fig steps
strats = ["Cloud-only", "Fog-only", "Edge-only", "Plan-cloud/execute-fog", "Privacy-constrained adaptive"]
fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.0), dpi=300)
for i, s in enumerate(strats):
    rr = [r for r in S["steps"] if r["strategy"] == s]
    K = [r["K"] for r in rr]
    axs[0].plot(K, [r["p50"] for r in rr], color=C[i], marker="o", ms=4, lw=2, label=s)
    axs[1].plot(K, [r["miss20"] for r in rr], color=C[i], marker="o", ms=4, lw=2, label=s)
axs[0].set_yscale("log"); axs[0].set_ylabel("Median episode latency (s, log scale)"); axs[0].set_xlabel("Agent steps per episode")
axs[0].set_title("(a) Median latency", loc="left", fontsize=9)
axs[1].set_ylabel("Episodes exceeding 20 s (%)"); axs[1].set_xlabel("Agent steps per episode"); axs[1].set_title("(b) Deadline misses", loc="left", fontsize=9)
for a in axs: a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.12, 1, 1)); save(fig, "Fig3_ch1_steps")
# Fig RTT
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.9), dpi=300)
sel = ["Cloud-only", "Fog-only", "Plan-cloud/execute-fog", "Privacy-constrained adaptive"]; ci = [0, 1, 3, 4]
for s, c in zip(sel, ci):
    rr = [r for r in S["rtt"] if r["strategy"] == s]
    x = [1000 * r["rtt_cloud"] for r in rr]
    axs[0].plot(x, [r["p50"] for r in rr], color=C[c], marker="o", ms=4, lw=2, label=s)
    axs[0].plot(x, [r["p95"] for r in rr], color=C[c], ls="--", lw=1.2)
    axs[1].plot(x, [r["cloud_tokens"] for r in rr], color=C[c], marker="o", ms=4, lw=2, label=s)
axs[0].set_xlabel("Edge-to-cloud round-trip time (ms)"); axs[0].set_ylabel("Episode latency (s)"); axs[0].set_title("(a) Median (solid), 95th pct. (dashed)", loc="left", fontsize=8.5)
axs[1].set_xlabel("Edge-to-cloud round-trip time (ms)"); axs[1].set_ylabel("Cloud tokens per episode"); axs[1].set_title("(b) Cloud token volume", loc="left", fontsize=8.5)
for a in axs: a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
axs[1].set_ylim(0, 2500)
h, l = axs[1].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.13, 1, 1)); save(fig, "Fig4_ch1_rtt")
# Fig architecture
def box(ax, x, y, w, h, text, fc="#ffffff", ec="#444444", fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=TXT, fontweight="bold" if bold else "normal")
def arrow(ax, p, q, text=None, ls="-", tx=0, ty=0.1, both=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=9, lw=1, color="#444444", linestyle=ls))
    if text: ax.text((p[0] + q[0]) / 2 + tx, (p[1] + q[1]) / 2 + ty, text, ha="center", fontsize=6.5, color=SEC)
fig, ax = plt.subplots(figsize=(6.6, 5.4), dpi=300); ax.set_xlim(0, 10); ax.set_ylim(0, 8.4); ax.axis("off")
tiers = [("CLOUD tier  (WAN, 20–300 ms)", 6.05, "#eaf2fc", C[0]), ("FOG tier  (on-premises, ~5 ms)", 3.15, "#fff1ea", C[1]), ("EDGE tier  (device, <1 ms)", 0.25, "#e6f7f2", C[2])]
for name, y, fc, ec in tiers:
    ax.add_patch(FancyBboxPatch((0.1, y), 9.8, 2.1, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(9.75, y + 1.86, name, fontsize=7.6, fontweight="bold", color=TXT, ha="right")
rows = {6.05: ["Deliberative planner\n(frontier LLM; long-horizon\ndecomposition, re-planning)", "Long-term knowledge\n(public corpora, model\nand policy updates)", "Fleet observability\n(aggregated, de-identified\ntelemetry and evaluation)"],
        3.15: ["Executor LLM\n(small/medium model;\ntool selection, summaries)", "Working and episodic memory\n(sensitive records,\nretrieval index)", "Tool gateway and policy\nenforcement point\n(audit log, redaction)"],
        0.25: ["Perception and filtering\n(sensor fusion, event\ndetection, compression)", "Reflex and safety interlocks\n(rule-based, deterministic,\ndeadline-bound)", "Actuation and local tools\n(devices, displays,\nlocal fallback)"]}
xs = [(0.4, 2.9), (3.55, 2.9), (6.7, 3.0)]
for y, texts in rows.items():
    for (x, w), t in zip(xs, texts): box(ax, x, y + 0.2, w, 1.3, t)
arrow(ax, (1.85, 4.65), (1.85, 6.25), both=True); ax.text(1.95, 5.62, "abstract task,\nredacted state", fontsize=6.5, color=SEC, va="center")
arrow(ax, (1.85, 1.75), (1.85, 3.35)); ax.text(1.95, 2.72, "events", fontsize=6.5, color=SEC, va="center")
arrow(ax, (3.3, 4.0), (3.55, 4.0), both=True); arrow(ax, (6.45, 4.0), (6.7, 4.0), both=True)
arrow(ax, (8.2, 3.35), (8.2, 1.75)); ax.text(8.3, 2.72, "approved calls", fontsize=6.5, color=SEC, va="center")
arrow(ax, (3.3, 1.1), (3.55, 1.1)); arrow(ax, (6.45, 1.1), (6.7, 1.1))
arrow(ax, (8.2, 4.65), (8.2, 6.25)); ax.text(8.3, 5.62, "aggregates only", fontsize=6.5, color=SEC, va="center")
ax.text(5.05, 5.62, "fallback: planning stays at the fog tier\nwhen the cloud is unreachable or data are sensitive", ha="center", va="center", fontsize=6.5, color=SEC, style="italic")
ax.text(5.05, 2.72, "fallback: edge reflexes keep the system\nin a safe state when the fog tier is unreachable", ha="center", va="center", fontsize=6.5, color=SEC, style="italic")
fig.tight_layout(); save(fig, "Fig1_ch1_arch")
print("ok")

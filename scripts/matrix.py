"""Run the bench over a matrix of workload shapes and chart the LLM results.

    python3 scripts/matrix.py run  scratch/matrix     # runs every cell, writes summary.csv and charts
    python3 scripts/matrix.py plot scratch/matrix     # redraws the charts from summary.csv

Extra flags after the directory go to every bench run, e.g.
    python3 scripts/matrix.py run scratch/matrix-timeout10 -client-timeout 10s

MATRIX_MODEL=rerank runs the same matrix on rerank instead of the LLM: the
size axis is documents per request (2-6, 4-16, 16-32), only rerank traffic
is sent, and latency is end to end with the 2s rerank target.
MATRIX_MODEL=embed does the same for embed: the size axis is the median
input length (200, 800, 2000 tokens) and the target is 3s.

MATRIX_POLICIES sets the policies to compare (default tsplit,drr). The bench
defaults to a lag cap of 2; the older matrices in results/ compared
fcfs,eevdf,drr with no cap (MATRIX_POLICIES=fcfs,eevdf,drr ... -lag-cap 0).

MATRIX_GRID=gpu4 picks the small grid used on the real GPU (1000-token
prompts, burst 1 and 3, skew 0 and 1.5, one seed); gpu12 is the same at all
three prompt lengths. MATRIX_KEEP_SAMPLES=1 keeps every run's per-request
samples (runs/*.csv.gz: latency, tenant, input, lead over its fair share,
arrival time) for charts. MATRIX_WORKERS sets how
many runs go at once (default: cores - 2; use 1 on a real GPU).

Axes: burstiness x tenant skew x LLM prompt length, each policy, several
seeds. Each prompt length runs at its own heavy load, about twice its peak
hour (where premium p99 time to first token is a few seconds), so the LLM
scheduler has requests from two or more tenants waiting on most picks and
its choice is what's being tested. For every run it records LLM time to
first token percentiles, the share of requests whose first token came within
the 2s target, full LLM goodput, and the share of contested picks, then
deletes the raw samples.
"""

import csv
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

BURSTS = [1, 2, 3]
SKEWS = [0, 1, 1.5]
# Prompt length -> (premium, free) tenants: about 2x the peak-hour load.
LOADS = {300: (76, 172), 1000: (40, 90), 2000: (26, 58)}
SEEDS = [1, 2, 3]
if os.environ.get("MATRIX_GRID") == "gpu4":
    BURSTS, SKEWS, LOADS, SEEDS = [1, 3], [0, 1.5], {1000: (40, 90)}, [1]
elif os.environ.get("MATRIX_GRID") == "gpu12":
    BURSTS, SKEWS, SEEDS = [1, 3], [0, 1.5], [1]
# MATRIX_KEEP_SAMPLES=1 keeps each run's per-request samples (gzipped) for
# charts instead of deleting them.
KEEP_SAMPLES = os.environ.get("MATRIX_KEEP_SAMPLES") == "1"
MODEL = os.environ.get("MATRIX_MODEL", "llm")
# Rerank sizes, keyed by the most documents per request: (min, max) docs.
RERANK_DOCS = {6: (2, 6), 16: (4, 16), 32: (16, 32)}
if MODEL == "rerank":
    # About twice what the rerank GPU can serve, for each size.
    LOADS = {6: (350, 788), 16: (160, 360), 32: (80, 180)}
elif MODEL == "embed":
    # Median input tokens -> tenants, about twice what the embed GPU can serve.
    LOADS = {200: (1600, 3600), 800: (400, 900), 2000: (200, 450)}
WORKERS = int(os.environ.get("MATRIX_WORKERS") or max(1, (os.cpu_count() or 4) - 2))
POLICIES = os.environ.get("MATRIX_POLICIES", "tsplit,drr").split(",")
EXTRA = []  # extra bench flags from the command line
COMMON = ["-sleeper=false", "-duration", "5m", "-llm-output-median", "130",
          "-premium-weight", "5000", "-free-weight", "1", "-policies", ",".join(POLICIES)]
PCTS = [50, 90, 99, 99.9]

FIELDS = ["model", "size", "burst", "skew", "seed", "premium", "free", "policy", "tier",
          "contested", "ttft_slo", "goodput", "timed_out", "n"] + [f"p{p:g}" for p in PCTS]


def run_cell(out, bench, inp, burst, skew, seed):
    prem, free = LOADS[inp]
    name = f"in{inp}_b{burst:g}_s{skew:g}_seed{seed}"
    txt, samples = out / "runs" / f"{name}.txt", out / "runs" / f"{name}.csv"
    if txt.exists() and "Requests:" in txt.read_text():
        return name, None  # already done
    if MODEL == "rerank":
        lo, hi = RERANK_DOCS[inp]
        size_args = ["-endpoints", "rerank", "-rerank-docs-min", str(lo), "-rerank-docs-max", str(hi)]
    elif MODEL == "embed":
        size_args = ["-endpoints", "embed", "-embed-input-median", str(inp)]
    else:
        size_args = ["-llm-input-median", str(inp)]
    args = [str(bench)] + size_args + ["-burst", str(burst), "-skew", str(skew),
            "-seed", str(seed), "-premium", str(prem), "-free", str(free), "-samples", str(samples)] + COMMON + EXTRA
    with open(txt, "w") as f:
        subprocess.run(args, stdout=f, stderr=subprocess.DEVNULL, check=True)
    rows = summarize(txt, samples, inp, burst, skew, seed, prem, free)
    if KEEP_SAMPLES:
        subprocess.run(["gzip", "-f", str(samples)], check=True)
    else:
        samples.unlink()
    return name, rows


def summarize(txt, samples, inp, burst, skew, seed, prem, free):
    ttft = defaultdict(list)
    with open(samples, newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] == MODEL and r["metric"] == ("ttft" if MODEL == "llm" else "e2e"):
                ttft[(r["policy"], r["tier"])].append(float(r["ms"]))
    goodput, ttft_slo, contested, timed_out = {}, {}, {}, {}
    section = ""
    for line in txt.read_text().splitlines():
        if line and not line.startswith(" "):
            section = line
            continue
        pcts = re.findall(r"(\d+)%", line)
        if section.startswith("Goodput"):
            m = re.match(rf"\s+{MODEL} (premium|free)\s", line)
            if m:
                goodput.update({(p, m.group(1)): int(g) for p, g in zip(POLICIES, pcts)})
        elif section.startswith("LLM time to first token within SLO"):
            m = re.match(r"\s+(premium|free)\s", line)
            if m:
                ttft_slo.update({(p, m.group(1)): int(g) for p, g in zip(POLICIES, pcts)})
        elif section.startswith("Requests:"):
            m = re.match(rf"\s+{MODEL} (premium|free)\s+(.*)", line)
            if m:
                for p, cell in zip(POLICIES, re.split(r"\s{2,}", m.group(2).strip())):
                    parts = [int(x) for x in cell.split(" / ")]
                    timed_out[(p, m.group(1))] = parts[2] if len(parts) == 4 else 0
        elif section.startswith("Scheduler choice"):
            if re.match(rf"\s+{MODEL}\s", line):
                contested.update({p: int(g) for p, g in zip(POLICIES, pcts)})
    if MODEL != "llm":
        ttft_slo = goodput  # embed / rerank: SLO attainment is goodput
    rows = []
    for pol in POLICIES:
        for tier in ("premium", "free"):
            v = np.array(ttft[(pol, tier)])
            row = dict(model=MODEL, size=inp, burst=burst, skew=skew, seed=seed, premium=prem, free=free,
                       policy=pol, tier=tier, contested=contested.get(pol, ""),
                       ttft_slo=ttft_slo.get((pol, tier), ""), goodput=goodput.get((pol, tier), ""),
                       timed_out=timed_out.get((pol, tier), ""), n=len(v))
            for p in PCTS:
                row[f"p{p:g}"] = round(float(np.percentile(v, p)), 1) if len(v) else ""
            rows.append(row)
    return rows


def run(out):
    out = Path(out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    bench = out / "bench"
    subprocess.run(["go", "build", "-o", str(bench), "./cmd/bench"], check=True)

    summary = out / "summary.csv"
    done = set()
    if summary.exists():
        with open(summary, newline="") as f:
            done = {(int(r.get("size") or r["input_median"]), float(r["burst"]), float(r["skew"]), int(r["seed"]))
                    for r in csv.DictReader(f)}
    cells = [(i, b, s, seed) for i in LOADS for b in BURSTS for s in SKEWS for seed in SEEDS
             if (i, float(b), float(s), seed) not in done]
    print(f"{len(cells)} runs to go ({len(done)} already in {summary})")

    new = not summary.exists()
    with open(summary, "a", newline="") as f, ThreadPoolExecutor(WORKERS) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        futures = [pool.submit(run_cell, out, bench, *c) for c in cells]
        for i, fut in enumerate(futures, 1):
            name, rows = fut.result()
            if rows:
                w.writerows(rows)
                f.flush()
            print(f"  [{i}/{len(cells)}] {name}", flush=True)
    bench.unlink(missing_ok=True)
    plot(out)


# --- charts -----------------------------------------------------------------

COLORS = {"eevdf": "#2a78d6", "drr": "#eb6834", "tdrr": "#e34948", "fcfs": "#1baf7a", "split": "#8a4fd3",
          "teevdf": "#7fb2ec", "tsplit": "#c3a2ef"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load(out):
    data = defaultdict(list)  # (inp, burst, skew, policy, tier, metric) -> values over seeds
    with open(Path(out) / "summary.csv", newline="") as f:
        for r in csv.DictReader(f):
            key = (int(r.get("size") or r["input_median"]), float(r["burst"]), float(r["skew"]), r["policy"], r["tier"])
            for metric in ["contested", "ttft_slo", "goodput"] + [f"p{p:g}" for p in PCTS]:
                if r[metric] != "":
                    data[key + (metric,)].append(float(r[metric]))
    return data


def plot(out):
    try:
        import matplotlib
    except ImportError:
        print("matplotlib isn't installed here; copy summary.csv back and run `plot` locally")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt

    data = load(out)
    # The grid comes from the data, so any summary.csv can be drawn.
    with open(Path(out) / "summary.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    bursts = sorted({float(r["burst"]) for r in rows})
    skews = sorted({float(r["skew"]) for r in rows})
    loads = {int(r.get("size") or r["input_median"]): (int(r["premium"]), int(r["free"])) for r in rows}
    model = rows[0].get("model") or "llm"
    size_label = {"rerank": lambda s: "%d–%d docs per request" % RERANK_DOCS[s],
                  "embed": lambda s: f"input median {s} tokens"}.get(model, lambda s: f"prompt median {s} tokens")
    cats = [(b, s) for b in bursts for s in skews]
    labels = [f"burst {b:g}\nskew {s:g}" for b, s in cats]
    x = np.arange(len(cats))
    offsets = {p: (i - (len(POLICIES) - 1) / 2) * 0.22 for i, p in enumerate(POLICIES)}

    def figure(fname, title, rows, log, fmt_y):
        fig, axes = plt.subplots(len(rows), len(loads), figsize=(max(7, 5.7 * len(loads)), 3.6 * len(rows)),
                                 layout="constrained", squeeze=False, sharey="row")
        fig.suptitle(title, color=INK, fontsize=13, x=0.005, ha="left")
        for ri, (row_title, tier, metric) in enumerate(rows):
            for ci, inp in enumerate(sorted(loads)):
                ax = axes[ri][ci]
                prem, free = loads[inp]
                for pol in POLICIES:
                    mean, lo, hi = [], [], []
                    for b, s in cats:
                        v = data.get((inp, float(b), float(s), pol, tier, metric), [])
                        mean.append(np.mean(v) if v else np.nan)
                        lo.append(np.min(v) if v else np.nan)
                        hi.append(np.max(v) if v else np.nan)
                    mean, lo, hi = map(np.array, (mean, lo, hi))
                    ax.errorbar(x + offsets[pol], mean, yerr=[mean - lo, hi - mean], fmt="o", ms=6,
                                color=COLORS[pol], ecolor=COLORS[pol], elinewidth=1.5, capsize=0,
                                label=pol if (ri, ci) == (0, 0) else None)
                if ri == 0:
                    cs = [v for k, vs in data.items() if k[0] == inp and k[5] == "contested" for v in vs]
                    ax.set_title(f"{size_label(inp)} · {prem} premium + {free} free\n"
                                 f"contested picks {min(cs):.0f}–{max(cs):.0f}%" if cs else
                                 f"{size_label(inp)} · {prem} premium + {free} free",
                                 loc="left", color=INK, fontsize=10)
                if ci == 0:
                    ax.set_ylabel(row_title, color=MUTED)
                if log:
                    ax.set_yscale("log")
                ax.yaxis.set_major_formatter(mt.FuncFormatter(fmt_y))
                ax.set_xticks(x, labels if ri == len(rows) - 1 else [""] * len(x), fontsize=8, color=MUTED)
                ax.grid(True, axis="y", color=GRID, linewidth=0.8)
                ax.set_axisbelow(True)
                ax.tick_params(colors=MUTED, labelsize=8)
                for s in ("top", "right"):
                    ax.spines[s].set_visible(False)
                for s in ("left", "bottom"):
                    ax.spines[s].set_color(GRID)
        if log:
            for ri, (_, tier, metric) in enumerate(rows):
                vals = [v for k, vs in data.items() if k[4] == tier and k[5] == metric for v in vs if v > 0]
                if vals:
                    axes[ri][0].set_ylim(min(vals) / 1.5, max(vals) * 1.5)
        fig.legend(loc="outside upper right", frameon=False, ncols=4, labelcolor=INK,
                   title="dot = mean over seeds, bar = min to max", title_fontsize=8, alignment="right")
        path = Path(out) / fname
        fig.savefig(path, dpi=130, facecolor="white")
        plt.close(fig)
        print(f"saved {path}")

    secs = lambda v, _: f"{v / 1000:g}s" if v >= 1000 else f"{v:g}ms"
    pct = lambda v, _: f"{v:g}%"
    if model in ("rerank", "embed"):
        name, target = ("Rerank", "2s") if model == "rerank" else ("Embed", "3s")
        figure(f"{model}-slo.png", f"{name} requests finished within {target}",
               [("premium", "premium", "ttft_slo"), ("free", "free", "ttft_slo")], False, pct)
        figure(f"{model}-latency-premium.png", f"{name} premium latency, end to end",
               [("p50", "premium", "p50"), ("p99", "premium", "p99"), ("p99.9", "premium", "p99.9")], True, secs)
        figure(f"{model}-latency-free.png", f"{name} free latency, end to end",
               [("p50", "free", "p50"), ("p99", "free", "p99")], True, secs)
        return
    figure("llm-ttft-slo.png", "LLM requests with first token within 2s",
           [("premium", "premium", "ttft_slo"), ("free", "free", "ttft_slo")], False, pct)
    figure("llm-ttft-premium.png", "LLM premium time to first token",
           [("p50", "premium", "p50"), ("p99", "premium", "p99"), ("p99.9", "premium", "p99.9")], True, secs)
    figure("llm-ttft-free.png", "LLM free time to first token",
           [("p50", "free", "p50"), ("p99", "free", "p99")], True, secs)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("run", "plot"):
        sys.exit(__doc__)
    EXTRA = sys.argv[3:]
    {"run": run, "plot": plot}[sys.argv[1]](sys.argv[2])

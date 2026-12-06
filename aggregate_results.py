"""Aggregate pipeline outputs into tables and two figures.

Reads
  <results>/scripted.json            scripted controllers (random, sticky, chase, aim); one run, episodes are the sample
  <results>/eval_s<seed>.json        learned controllers (bc, mpc, mpc_head) for each world-model/BC seed
  <runs>/bh_r*_s<seed>/metrics.json  world-model error vs horizon, per seed
  <runs>/bh_r*_s<seed>/diagnose.json real-vs-model action response, per seed (optional)
Writes in <out>
  SUMMARY.md, controllers.csv, wm_error_vs_horizon.png, controllers.png

Statistics: scripted controllers report mean +/- standard error over episodes. Learned controllers report the mean
of per-seed means +/- the standard deviation ACROSS seeds (n seeds), because seeds, not episodes, are the unit of
replication for a trained model; the pooled-episode standard error is shown too.
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Validated categorical slots 1-3 (light mode) from the dataviz reference palette; text uses neutral inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = [("shaped_return", "Return (v2)"), ("ball_progress_m", "Ball progress toward goal (m)"),
           ("min_agent_ball_dist", "Closest approach to ball (m)"), ("goals_for", "Goals for"),
           ("goals_against", "Goals against")]
SCRIPTED = ["random", "sticky", "chase", "aim"]
LEARNED = ["bc", "mpc", "mpc_head"]
LABELS = {"random": "random", "sticky": "sticky", "chase": "chase bot", "aim": "aim bot", "bc": "behaviour cloning",
          "mpc": "MPC (reward from predicted states)", "mpc_head": "MPC (learned reward head)"}


def seed_of(path):
    m = re.search(r"_s(\d+)", os.path.basename(path.rstrip("/")))
    return int(m.group(1)) if m else None


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    table, lines = {}, []

    # ---- scripted controllers
    sp = os.path.join(args.results, "scripted.json")
    if os.path.exists(sp):
        for k, v in json.load(open(sp))["results"].items():
            eps = v["episodes"]
            table[k] = {m: dict(mean=float(np.mean([e[m] for e in eps])),
                                err=float(np.std([e[m] for e in eps], ddof=1) / np.sqrt(len(eps))) if len(eps) > 1 else float("nan"),
                                n=len(eps), kind="se over episodes") for m, _ in METRICS}
    # ---- learned controllers, per seed
    files = sorted(glob.glob(os.path.join(args.results, "eval_s*.json")))
    per_seed = {}
    for f in files:
        s = seed_of(f)
        for k, v in json.load(open(f))["results"].items():
            per_seed.setdefault(k, {})[s] = v["episodes"]
    for k, by_seed in per_seed.items():
        table[k] = {}
        for m, _ in METRICS:
            sm = np.array([np.mean([e[m] for e in eps]) for eps in by_seed.values()])
            pooled = np.array([e[m] for eps in by_seed.values() for e in eps])
            table[k][m] = dict(mean=float(sm.mean()), err=float(sm.std(ddof=1)) if len(sm) > 1 else float("nan"),
                               n=len(sm), kind=f"std across {len(sm)} seeds",
                               pooled_se=float(pooled.std(ddof=1) / np.sqrt(len(pooled))) if len(pooled) > 1 else float("nan"))

    # ---- controllers table
    fmt = lambda c: f"{c['mean']:.2f} ({c['err']:.2f})"
    lines += ["# Results summary", "",
              "Scripted controllers: mean (standard error over episodes). Learned controllers: mean of per-seed means "
              "(standard deviation across seeds). Same held-out episode seeds for every controller.", "",
              "| Controller | " + " | ".join(n for _, n in METRICS) + " | Sample |", "|---|" + "---|" * (len(METRICS) + 1)]
    rows_csv = []
    for k in SCRIPTED + LEARNED:
        if k not in table:
            continue
        t = table[k]
        lines.append(f"| {LABELS[k]} | " + " | ".join(fmt(t[m]) for m, _ in METRICS) + f" | {t['shaped_return']['kind']} (n={t['shaped_return']['n']}) |")
        rows_csv.append([k] + [x for m, _ in METRICS for x in (t[m]["mean"], t[m]["err"])])
    with open(os.path.join(args.out, "controllers.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["controller"] + [f"{m}_{s}" for m, _ in METRICS for s in ("mean", "err")]); w.writerows(rows_csv)

    # ---- world-model error vs horizon
    wm = {}
    for f in sorted(glob.glob(os.path.join(args.runs, "bh_r*_s*", "metrics.json"))):
        d = json.load(open(f)); val = next(iter(d.values()))["val"]
        wm[seed_of(os.path.dirname(f))] = val
    if wm:
        hs = sorted({int(re.search(r"h(\d+)", k).group(1)) for v in wm.values() for k in v if k.startswith("model_h")})
        arr = lambda p: np.array([[v[f"{p}_h{h}"] for h in hs] for v in wm.values()])
        mo, nc = arr("model"), arr("nochange")
        lines += ["", f"## World-model error vs horizon (validation, normalised state MSE; mean (std across {len(wm)} seeds))", "",
                  "| Horizon (model steps) | " + " | ".join(str(h) for h in hs) + " |", "|---|" + "---|" * len(hs),
                  "| model | " + " | ".join(f"{a:.3f} ({b:.3f})" for a, b in zip(mo.mean(0), mo.std(0, ddof=1) if len(mo) > 1 else np.zeros(len(hs)))) + " |",
                  "| predict no change | " + " | ".join(f"{a:.3f}" for a in nc.mean(0)) + " |"]
        fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=160)
        series = [(nc, ORANGE, "predict no change"), (mo, BLUE, "world model")]
        ends = [a.mean(0)[-1] for a, _, _ in series]
        span = max(max(a.mean(0).max() for a, _, _ in series), 1e-6)
        gap = 0.07 * span                                   # keep end labels apart when the lines converge
        ypos = list(ends)
        if abs(ends[0] - ends[1]) < gap:
            mid = (ends[0] + ends[1]) / 2
            hi = 0 if ends[0] >= ends[1] else 1
            ypos[hi], ypos[1 - hi] = mid + gap / 2, mid - gap / 2
        for (arr_, col, name), yl in zip(series, ypos):
            m_, s_ = arr_.mean(0), (arr_.std(0, ddof=1) if len(arr_) > 1 else np.zeros(len(hs)))
            ax.plot(hs, m_, color=col, linewidth=2, marker="o", markersize=5, label=name)
            ax.fill_between(hs, m_ - s_, m_ + s_, color=col, alpha=0.15, linewidth=0)
            ax.annotate(name, (hs[-1], yl), xytext=(8, 0), textcoords="offset points", color=INK, fontsize=9, va="center")
        ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK)
        ax.set_xlabel("Prediction horizon (model steps)", color=INK2, fontsize=9)
        ax.set_ylabel("Normalised state error (MSE)", color=INK2, fontsize=9)
        ax.set_title(f"World model vs predict-no-change ({len(wm)} seed{'s' if len(wm) > 1 else ''}; band = std across seeds)", color=INK, fontsize=10, loc="left")
        ax.set_xlim(min(hs) - 0.5, max(hs) * 1.45); ax.set_ylim(bottom=0); style(ax)
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "wm_error_vs_horizon.png")); plt.close(fig)

    # ---- action-response diagnostic
    dg = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.runs, "bh_r*_s*", "diagnose.json")))]
    if dg:
        lines += ["", f"## Action response, real vs model (change in agent-ball distance in metres; mean over {len(dg)} seeds)", "",
                  "| Regime / action | real | model | mean abs error |", "|---|---|---|---|"]
        for key in dg[0]:
            lines.append(f"| {key} | {np.mean([d[key]['real'] for d in dg]):+.2f} | {np.mean([d[key]['model'] for d in dg]):+.2f} | {np.mean([d[key]['abs_err'] for d in dg]):.2f} |")

    # ---- controllers figure (two panels, one hue, error bars)
    names = [k for k in SCRIPTED + LEARNED if k in table]
    if names:
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=160, sharey=True)
        for ax, (m, title) in zip(axes, [("shaped_return", "Return (v2)"), ("min_agent_ball_dist", "Closest approach to ball (m)")]):
            y = np.arange(len(names))[::-1]
            ax.errorbar([table[k][m]["mean"] for k in names], y, xerr=[table[k][m]["err"] for k in names],
                        fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.2, capsize=0, markersize=6)
            ax.set_yticks(y); ax.set_yticklabels([LABELS[k] for k in names], fontsize=9, color=INK)
            ax.set_title(title, color=INK, fontsize=10, loc="left"); style(ax)
            ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, linewidth=0.6)
            if m == "shaped_return":
                ax.axvline(0, color=INK2, linewidth=0.8)
        fig.suptitle("Controllers in the real simulator (bars: scripted = SE over episodes, learned = std across seeds)", color=INK2, fontsize=9, x=0.01, ha="left")
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "controllers.png")); plt.close(fig)
    with open(os.path.join(args.out, "SUMMARY.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n\n![world model error](wm_error_vs_horizon.png)\n\n![controllers](controllers.png)\n")
    print("\n".join(lines)); print("\nwrote", args.out)


if __name__ == "__main__":
    main()

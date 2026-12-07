"""Figures and a summary table from scale_results/scaling.csv (median over repeats).

    python -m chip.scale.plots            -> scale_results/*.png, summary.json, summary.md
"""
from __future__ import annotations

import json
from pathlib import Path

from .run_scaling import RESULTS

# one fixed colour per implementation, used in every figure
COLORS = {"python": "#555555", "spark/combine": "#1f6fb4", "spark/nocombine": "#8fbce6",
          "spark/dataframe": "#2a9d8f", "hadoop/combiner": "#d9822b", "hadoop/nocombiner": "#f2c28b",
          "spark/precomputed": "#1f6fb4", "spark/encoder": "#c2410c", "python/precomputed": "#555555",
          "python/encoder": "#555555", "python/gpu": "#7c3aed"}
SIZE_LABEL = {600: "600", 10_000: "10K", 100_000: "100K", 1_000_000: "1M"}


def load():
    import pandas as pd
    df = pd.read_csv(RESULTS / "scaling.csv")
    df["key"] = df["impl"] + "/" + df["variant"].where(df["impl"] != "python", df["variant"])
    df.loc[(df.job == "A") & (df.impl == "python"), "key"] = "python"
    df["detail"] = df["detail"].apply(lambda s: json.loads(s) if isinstance(s, str) and s else {})
    df["checked_by"] = ""
    _apply_offline_checks(df)
    return df


def _apply_offline_checks(df) -> None:
    """Fill in the verdict of runs that had no single-node reference when they ran.

    The 100K Spark encoder run was checked afterwards against the precomputed reference
    (encoder_100k_check.json). A check with no mismatches marks the matching rows correct.
    """
    import re
    for path in sorted(RESULTS.glob("*_check.json")):
        for c in json.loads(path.read_text(encoding="utf-8")).get("checks", []):
            m = re.fullmatch(r"knn_spark_(\w+?)_w(\d+)", c.get("got", ""))
            if not m or c.get("mismatched") != 0:
                continue
            rows = ((df.job == "B") & (df.impl == "spark") & (df.variant == m[1])
                    & (df["size"] == c["size"]) & (df.workers == int(m[2])) & df.correct.isna())
            df.loc[rows, "correct"] = True
            df.loc[rows, "checked_by"] = f"{c['reference']} ({path.name})"


def medians(df):
    g = df.groupby(["job", "key", "size", "workers"])
    out = g["seconds"].median().rename("seconds").to_frame()
    out["shuffle_bytes"] = g["shuffle_bytes"].median()
    out["reps"] = g.size()
    out["all_correct"] = g["correct"].apply(lambda s: bool((s.astype(str) == "True").all()))
    out["checked_by"] = g["checked_by"].agg(lambda s: next((x for x in s if x), ""))
    return out.reset_index()


def _style(ax, title, xlabel, ylabel, logy=False, logx=False):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if logy: ax.set_yscale("log")
    if logx: ax.set_xscale("log")
    ax.grid(True, alpha=0.25, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_time_and_speedup(m, job, keys, fname, title):
    import matplotlib.pyplot as plt
    sizes = sorted(m[m.job == job]["size"].unique())
    fig, axes = plt.subplots(2, len(sizes), figsize=(3.4 * len(sizes), 6.4), squeeze=False)
    for c, n in enumerate(sizes):
        sub = m[(m.job == job) & (m["size"] == n)]
        base = sub[sub.key.str.startswith("python")]["seconds"].min()
        for k in keys:
            s = sub[sub.key == k].sort_values("workers")
            if s.empty:
                continue
            axes[0, c].plot(s.workers, s.seconds, "o-", color=COLORS.get(k), label=k, ms=4)
            if (s.workers == 1).any():
                t1 = float(s[s.workers == 1].seconds.iloc[0])
                axes[1, c].plot(s.workers, t1 / s.seconds, "o-", color=COLORS.get(k), ms=4)
        if base == base:     # not NaN
            axes[0, c].axhline(base, color=COLORS["python"], ls="--", lw=1, label="single-node python")
        axes[1, c].plot([1, 8], [1, 8], color="#bbbbbb", lw=1, ls=":")
        _style(axes[0, c], f"{SIZE_LABEL.get(n, n)} cases", "workers", "seconds (median)", logy=True)
        _style(axes[1, c], "", "workers", "speedup vs 1 worker")
        for ax in axes[:, c]:
            ax.set_xticks([1, 2, 4, 8])
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS / fname, dpi=150)
    plt.close(fig)


def fig_crossover(m, fname="crossover.png"):
    """Wall time vs data size: one machine against 8 workers, both jobs."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, job, keys in ((axes[0], "A", ["python", "spark/combine", "hadoop/combiner"]),
                          (axes[1], "B", ["python/precomputed", "spark/precomputed", "python/encoder",
                                          "spark/encoder", "python/gpu"])):
        for k in keys:
            s = m[(m.job == job) & (m.key == k)]
            if s.empty:
                continue
            if not k.startswith("python"):
                s = s[s.workers == s.workers.max()]
            s = s.sort_values("size")
            lbl = k if k.startswith("python") else f"{k} ({int(s.workers.max())} workers)"
            ax.plot(s["size"], s.seconds, "o-", color=COLORS.get(k), label=lbl, ms=4,
                    ls="--" if k.startswith("python") else "-")
        _style(ax, f"Job {job}: where the cluster overtakes one machine", "cases", "seconds (median)",
               logy=True, logx=True)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / fname, dpi=150)
    plt.close(fig)


def fig_combiner(m, fname="combiner.png"):
    import matplotlib.pyplot as plt
    pairs = [("hadoop/combiner", "hadoop/nocombiner"), ("spark/combine", "spark/nocombine")]
    sub = m[(m.job == "A") & (m.workers == 4)]
    sizes = sorted(sub["size"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    width = 0.2
    for j, (a, b) in enumerate(pairs):
        for i, k in enumerate((a, b)):
            s = sub[sub.key == k].set_index("size").reindex(sizes)
            x = [p + (2 * j + i - 1.5) * width for p in range(len(sizes))]
            axes[0].bar(x, s.shuffle_bytes / 2**20, width, color=COLORS[k], label=k)
            axes[1].bar(x, s.seconds, width, color=COLORS[k], label=k)
    for ax, title, yl in ((axes[0], "Job A shuffle volume (4 workers)", "MiB shuffled"),
                          (axes[1], "Job A runtime (4 workers)", "seconds (median)")):
        ax.set_xticks(range(len(sizes)), [SIZE_LABEL.get(n, n) for n in sizes])
        _style(ax, title, "cases", yl, logy=True)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / fname, dpi=150)
    plt.close(fig)


def fig_phases(df, fname="jobB_phases.png"):
    """Job B wall time split into query / map (model load, embed, project+top-k) / merge."""
    import matplotlib.pyplot as plt
    b = df[(df.job == "B") & (df.impl == "spark")]
    panels = [(v, n) for v, n in sorted({(r.variant, r["size"]) for _, r in b.iterrows()},
                                        key=lambda t: (t[0], t[1]))]
    panels = [p for p in panels if p in {("encoder", 10_000), ("encoder", 100_000), ("precomputed", 1_000_000),
                                         ("precomputed", 100_000)}] or panels[:4]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.8), squeeze=False)
    parts = [("query_s", "queries on driver", "#9ca3af"), ("load", "model load (slowest task)", "#f59e0b"),
             ("embed", "embed (slowest task)", "#c2410c"), ("rest", "project + top-k + overhead", "#1f6fb4"),
             ("merge_s", "merge (reduce)", "#16a34a")]
    for ax, (variant, n) in zip(axes[0], panels):
        sub = b[(b.variant == variant) & (b["size"] == n)]
        ws = sorted(sub.workers.unique())
        rows = []
        for w in ws:
            d = sub[sub.workers == w].iloc[len(sub[sub.workers == w]) // 2].detail
            load, embed = d.get("task_model_load_s_max", 0), d.get("task_embed_s_max", 0)
            rows.append({"query_s": d.get("query_s", 0), "load": load, "embed": embed,
                         "rest": max(0.0, d.get("map_s", 0) - load - embed), "merge_s": d.get("merge_s", 0)})
        bottom = [0.0] * len(ws)
        for key, label, color in parts:
            vals = [r[key] for r in rows]
            ax.bar([str(w) for w in ws], vals, bottom=bottom, color=color, label=label, width=0.6)
            bottom = [x + y for x, y in zip(bottom, vals)]
        _style(ax, f"{variant}, {SIZE_LABEL.get(n, n)} cases", "workers", "seconds")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / fname, dpi=150)
    plt.close(fig)


def summary(m) -> dict:
    out = {}
    for (job, key), s in m.groupby(["job", "key"]):
        out.setdefault(job, {})[key] = [
            {"size": int(r["size"]), "workers": int(r.workers), "seconds": round(float(r.seconds), 3),
             "shuffle_bytes": None if r.shuffle_bytes != r.shuffle_bytes else int(r.shuffle_bytes),
             "reps": int(r.reps), "all_correct": bool(r.all_correct)}
            for _, r in s.sort_values(["size", "workers"]).iterrows()]
    return out


def markdown(m) -> str:
    lines = []
    for job in sorted(m.job.unique()):
        sub = m[m.job == job]
        ws = sorted(sub.workers.unique())
        lines += [f"### Job {job} (median seconds; ✓ = every run matched the single-node output)", "",
                  "| impl | cases | " + " | ".join(f"{w}w" for w in ws) + " |",
                  "|---|---:|" + "---:|" * len(ws)]
        notes = []
        for (key, n), s in sub.groupby(["key", "size"]):
            cells = []
            for w in ws:
                r = s[s.workers == w]
                if r.empty:
                    cells.append("")
                    continue
                mark = " ✓" if r.all_correct.iloc[0] else ""
                if r.checked_by.iloc[0]:
                    mark += "†"
                    notes.append(f"{key}, {SIZE_LABEL.get(int(n), n)} cases, {w}w: "
                                 f"checked afterwards against {r.checked_by.iloc[0]}")
                cells.append(f"{float(r.seconds.iloc[0]):.2f}{mark}")
            lines.append(f"| {key} | {SIZE_LABEL.get(int(n), n)} | " + " | ".join(cells) + " |")
        lines.append("")
        if notes:
            lines += ["† No single-node encoder reference exists at this size (about 1 h on CPU). "
                      "At 10K the CPU-encoder and GPU-precomputed references agree, so the "
                      "precomputed one is used:", ""] + [f"* {x}" for x in notes] + [""]
    return "\n".join(lines)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    df = load()
    m = medians(df)
    fig_time_and_speedup(m, "A", ["spark/combine", "spark/nocombine", "spark/dataframe", "hadoop/combiner",
                                  "hadoop/nocombiner"], "jobA_scaling.png", "Job A: success statistics")
    fig_time_and_speedup(m, "B", ["spark/precomputed", "spark/encoder"], "jobB_scaling.png",
                         "Job B: similar-case retrieval")
    fig_crossover(m)
    fig_combiner(m)
    fig_phases(df)
    (RESULTS / "summary.json").write_text(json.dumps(summary(m), indent=1), encoding="utf-8")
    (RESULTS / "summary.md").write_text(markdown(m), encoding="utf-8")
    print(f"[plots] wrote figures and summary to {RESULTS}")


if __name__ == "__main__":
    main()

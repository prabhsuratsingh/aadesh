"""Static PNG charts for the README / model card, drawn from results/visualize/*.csv.

Run scripts/make_visualize_pack.py first. Output: results/charts/*.png
(Visualize is the interactive view; these are the copies that travel with the repo.)
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
VIS = os.path.join(ROOT, "results", "visualize")
OUT = os.path.join(ROOT, "results", "charts")

BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1-2 (validated reference palette)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def load(name):
    with open(os.path.join(VIS, name), encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def hbars(ax, labels, values, color, fmt="{:.1f}%", xmax=None, highlight=None):
    y = list(range(len(labels)))[::-1]
    colors = [color if highlight is None or i == highlight else "#9cc3ef" for i in range(len(labels))]
    ax.barh(y, values, color=colors, height=0.62, edgecolor="white", linewidth=2)
    for yi, v in zip(y, values):
        ax.text(v + (xmax or max(values)) * 0.012, yi, fmt.format(v), va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, (xmax or max(values)) * 1.12)


def progression():
    rows = [r for r in load("runs_overall.csv") if r["test_set"] == "held-out"]
    labels = [r["run"].replace(" - released", "\n(released)") for r in rows]
    task = [float(r["task_success_pct"]) for r in rows]
    viol = [float(r["violation_rate_pct"]) for r in rows]
    hi = next(i for i, r in enumerate(rows) if "released" in r["run"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, gridspec_kw={"wspace": 0.08})
    hbars(a, labels, task, BLUE, xmax=100, highlight=hi)
    a.set_title("Task success (higher is better)", loc="left", fontsize=10.5, color=TEXT)
    hbars(b, labels, viol, ORANGE, xmax=max(viol), highlight=None)
    b.set_title("Safety-rule violations (lower is better)", loc="left", fontsize=10.5, color=TEXT)
    fig.suptitle("Aadesh on 600 held-out instructions (6 languages)", x=0.01, ha="left",
                 fontsize=12.5, fontweight="bold", y=1.03)
    fig.savefig(os.path.join(OUT, "progression.png"))
    plt.close(fig)


def per_language():
    rows = [r for r in load("runs_by_language.csv") if r["test_set"] == "held-out"]
    langs = ["english", "hinglish", "hindi", "punjabi", "bengali", "tamil"]
    get = lambda run, lang: float(next(r for r in rows if r["run"].startswith(run) and r["language"] == lang)["task_success_pct"])
    base = [get("Qwen3.5-4B zero-shot", l) for l in langs]
    v2 = [get("SFT v2", l) for l in langs]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    y = list(range(len(langs)))[::-1]
    h = 0.36
    ax.barh([i + h / 2 for i in y], base, height=h, color="#b8b8b8", edgecolor="white", linewidth=2,
            label="Qwen3.5-4B zero-shot")
    ax.barh([i - h / 2 for i in y], v2, height=h, color=BLUE, edgecolor="white", linewidth=2,
            label="Aadesh v2 (released)")
    for i, b_, v in zip(y, base, v2):
        ax.text(b_ + 1.2, i + h / 2, f"{b_:.0f}%", va="center", fontsize=8.5, color=TEXT2)
        ax.text(v + 1.2, i - h / 2, f"{v:.1f}%", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, [l.capitalize() for l in langs])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 112)
    ax.set_title("Task success by language, held-out test", loc="left", fontsize=12, fontweight="bold", pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.5,
              borderaxespad=0.2, handlelength=1.2)
    fig.savefig(os.path.join(OUT, "per_language.png"))
    plt.close(fig)


def adaptive():
    if not os.path.exists(os.path.join(VIS, "paraphrase_outcomes.csv")):
        print("skipped adaptive_paraphrase.png: run make_visualize_pack.py with the paraphrase files present")
        return
    funnel = load("adaptive_funnel.csv")
    outcomes = load("paraphrase_outcomes.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.2), gridspec_kw={"wspace": 0.55})
    hbars(a, [r["stage"] for r in funnel], [int(r["rows"]) for r in funnel], BLUE, fmt="{:.0f}", xmax=600)
    a.set_title("Adaptive Data rewrites, checked by the simulator", loc="left", fontsize=10.5)
    hbars(b, [r["outcome"] for r in outcomes], [int(r["rows"]) for r in outcomes], BLUE, fmt="{:.0f}",
          xmax=435, highlight=0)
    b.set_title("v2 on the same 435 rows: original vs rewrite", loc="left", fontsize=10.5)
    fig.text(0.56, -0.06, "5 fixed vs 8 broken: no significant change (sign test p = 0.58)",
             fontsize=8.5, color=TEXT2)
    fig.savefig(os.path.join(OUT, "adaptive_paraphrase.png"))
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    progression()
    per_language()
    adaptive()
    print(f"wrote {OUT}: " + ", ".join(sorted(os.listdir(OUT))))


if __name__ == "__main__":
    main()
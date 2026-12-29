"""Draw every figure in the README and the docs.

Two kinds of input: made-up tables from ``tabturing.toy`` and the summary numbers in ``results/``.
No competition row is needed or shown.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial import ConvexHull

from tabturing.competition import GENERATORS
from tabturing.features import _hull, _local_fit, _outside
from tabturing.generators import CPU_GENERATORS
from tabturing.rules import mean_possible
from tabturing.table import Schema
from tabturing.toy import make_toy_table

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, REAL = "#191919", "#666666", "#e4e4e4", "#c4c4c4"
BLUES = LinearSegmentedColormap.from_list("blues", ["#0e3d7e", "#257de0", "#84b9f3", "#cce3fd", "#f7fbff"])
NAMES = {
    "G1": "Perturbed row", "G2": "Two rows spliced", "G3": "TVAE",
    "G4": "Decision trees", "G5": "SMOTE", "G6": "Diffusion",
    "G7": "Adversarial forest", "G8": "CTGAN", "G9": "MST marginals",
}  # fmt: skip

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.major.size": 0, "ytick.major.size": 0,
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 200,
    }
)  # fmt: skip


def heading(fig: plt.Figure, title: str, subtitle: str, top: float) -> None:
    """Title and subtitle at the top left; ``top`` is where the plots start, in inches from above."""
    h = fig.get_figheight()
    fig.text(0.02, 1 - 0.18 / h, title, fontsize=15, fontweight="bold", va="top")
    fig.text(0.02, 1 - 0.53 / h, subtitle, fontsize=10, color=MUTED, va="top", linespacing=1.4)
    fig.subplots_adjust(top=1 - top / h)


def save(fig: plt.Figure, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def gallery(out: Path) -> None:
    """Nine generators on the same made-up table, seen through one border."""
    from tabturing.deep import DEEP_GENERATORS

    frame = make_toy_table(1600, seed=5)
    schema = Schema([frame], list(frame.columns))
    real = schema.encode(frame)
    i, j = schema.num.index("gross"), schema.num.index("net")
    recipes = {**CPU_GENERATORS, **DEEP_GENERATORS}
    fig, axes = plt.subplots(3, 3, figsize=(10, 10.4), sharex=True, sharey=True)
    lim = np.quantile(real.X[:, i], 0.985)
    for ax, g in zip(axes.flat, GENERATORS):
        fake = recipes[g](real, 1600, np.random.default_rng(7)).X[:, [i, j]]
        shown = fake[(fake <= lim).all(1)][:450]
        bad = shown[:, 1] > shown[:, 0]
        share = (fake[:, 1] > fake[:, 0]).mean()
        ax.scatter(real.X[:, i], real.X[:, j], s=5, color=REAL, linewidths=0, rasterized=True)
        ax.scatter(*shown[~bad].T, s=13, color=BLUE, alpha=0.75, linewidths=0)
        ax.scatter(*shown[bad].T, s=15, color=ORANGE, linewidths=0)
        ax.plot([0, lim], [0, lim], color=MUTED, lw=1)
        ax.set(xlim=(0, lim), ylim=(0, lim))
        ax.set_title(f"{g}  {NAMES[g]}", loc="left", fontsize=11, fontweight="bold")
        ax.set_title(f"{share:.0%} impossible", loc="right", fontsize=9.5, color=MUTED)
    for ax in axes[-1]:
        ax.set_xlabel("gross")
    for ax in axes[:, 0]:
        ax.set_ylabel("net")
    heading(
        fig, "Nine ways to fake a table",
        "A made-up table where net can never exceed gross. Each panel shows one generator's rows on top of the real ones.",
        1.45,
    )  # fmt: skip
    fig.legend(
        handles=[
            plt.Line2D([], [], marker="o", ls="", color=c, ms=7, label=t)
            for c, t in ((REAL, "real row"), (BLUE, "fake row"), (ORANGE, "fake row that cannot exist"))
        ],
        loc="upper left", bbox_to_anchor=(0.012, 1 - 0.78 / 10.4), ncol=3, frameon=False, handletextpad=0.2,
    )  # fmt: skip
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.055, hspace=0.2, wspace=0.08)
    save(fig, out, "generator_gallery")


def social(out: Path) -> None:
    """The 1280 x 640 card that GitHub and LinkedIn show next to a link."""
    frame = make_toy_table(1600, seed=5)
    schema = Schema([frame], list(frame.columns))
    real = schema.encode(frame)
    pair = [schema.num.index("gross"), schema.num.index("net")]
    fake = CPU_GENERATORS["G9"](real, 1600, np.random.default_rng(7)).X[:, pair]
    lim = np.quantile(real.X[:, pair[0]], 0.975)
    shown = fake[(fake <= lim).all(1)][:380]
    bad = shown[:, 1] > shown[:, 0]
    fig = plt.figure(figsize=(6.4, 3.2))
    ax = fig.add_axes((0.55, 0.07, 0.42, 0.86))
    ax.scatter(*real.X[:, pair].T, s=5, color=REAL, linewidths=0)
    ax.scatter(*shown[~bad].T, s=12, color=BLUE, alpha=0.8, linewidths=0)
    ax.scatter(*shown[bad].T, s=12, color=ORANGE, linewidths=0)
    ax.set(xlim=(0, lim), ylim=(0, lim), xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    fig.text(
        0.05, 0.86, "The Tabular\nTuring Test", fontsize=21, fontweight="bold", va="top", linespacing=1.15
    )
    fig.text(0.05, 0.5, "Which rows are fake,\nand which of nine generators\nmade them?", fontsize=11,
             color=MUTED, va="top", linespacing=1.5)  # fmt: skip
    fig.text(0.05, 0.12, "Kaggle, 22nd of 295 teams", fontsize=10, fontweight="bold")
    save(fig, out, "social_preview")


def clues(out: Path) -> None:
    """The three clues that did most of the work, on a made-up table."""
    frame = make_toy_table(1400, seed=8)
    schema = Schema([frame], list(frame.columns))
    everything = schema.encode(frame)
    real, fresh = everything.take(np.arange(1000)), everything.take(np.arange(1000, 1400))
    fake = CPU_GENERATORS["G1"](fresh, 400, np.random.default_rng(1))
    col = schema.num.index
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.9))

    ax = axes[0]
    scale = real.X.std(0)
    a, b, t = col("a"), col("b"), col("total")
    miss = [_local_fit(real.X / scale, x.X / scale, (a, b), t)[0] * scale[t] for x in (fresh, fake)]
    bins = np.logspace(-3.3, 1.6, 34)
    for m, c, label in zip(miss, (REAL, BLUE), ("real rows", "fake rows (G1)")):
        ax.hist(np.clip(m, bins[0], bins[-1]), bins, color=c, alpha=0.85, label=label, rwidth=0.92)
    ax.set(xscale="log", xlabel="how far total misses the value predicted from a and b", ylabel="rows")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_title("1  Tight links", loc="left", fontweight="bold")

    ax = axes[1]
    pair = [col("gross"), col("net")]
    R = real.X[:, pair]
    hull = ConvexHull(R)
    ring = np.r_[hull.vertices, hull.vertices[0]]
    ax.scatter(*R.T, s=6, color=REAL, linewidths=0, label="real rows")
    ax.plot(*R[ring].T, color=MUTED, lw=1.5)
    F = fake.X[:, pair]
    outside = _outside(_hull(R), F) > 1e-3
    ax.scatter(*F[outside].T, s=18, color=BLUE, linewidths=0, label="fake rows outside (G1)")
    lim = np.quantile(R[:, 0], 0.97)
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="gross", ylabel="net")
    ax.legend(frameon=False, loc="upper left", handletextpad=0.1)
    ax.set_title("2  Borders that real rows never cross", loc="left", fontweight="bold")

    ax = axes[2]
    n, m = col("count"), col("grade_mean")
    bars = []
    for x in (fresh, *(CPU_GENERATORS[g](fresh, 400, np.random.default_rng(2)) for g in ("G1", "G4", "G9"))):
        X = np.round(x.X, 3)
        bars.append(mean_possible(X[:, m], np.round(X[:, n]), 3).mean())
    labels = ["real", "G1", "G4", "G9"]
    ax.barh(labels, bars, height=0.42, color=[REAL, BLUE, BLUE, BLUE])
    for y, v in enumerate(bars):
        ax.text(v + 0.015, y, f"{v:.0%}", va="center")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(0, 1.12), xticks=[0, 0.5, 1], xlabel="rows where the mean is possible for the count")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title("3  Arithmetic that has to add up", loc="left", fontweight="bold")

    heading(
        fig, "Three clues that expose a fake row",
        "Made-up table. Every single cell of a fake can look normal. The cells just don't fit together.", 1.3,
    )  # fmt: skip
    fig.subplots_adjust(left=0.05, right=0.985, bottom=0.12, wspace=0.2)
    save(fig, out, "three_clues")


def timeline(results: Path, out: Path) -> None:
    data = json.loads((results / "history.json").read_text())
    rows = data["public"]
    x = [datetime.fromisoformat(r["when"]) for r in rows]
    y = [r["score"] for r in rows]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.step(x, y, where="post", color=BLUE, lw=2)
    ax.scatter(x, y, s=60, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    show = {"Starting point": (8, -14), "G5 is SMOTE": (10, -12), "Links between columns": (10, -12),
            "True G1 recipe": (10, -12), "Exact rules in 26 tables": (8, -20),
            "Stack of small parts": (-6, 12)}  # fmt: skip
    for r, a, b in zip(rows, x, y):
        if r["what"] in show:
            dx, dy = show[r["what"]]
            ax.annotate(f"{r['what']}  {b:.3f}", (a, b), (dx, dy), textcoords="offset points",
                        ha="right" if dx < 0 else "left")  # fmt: skip
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d Dec"))
    ax.set(ylim=(0.88, 0.99), xlim=(datetime(2026, 12, 21, 20), datetime(2026, 12, 27, 18)))
    ax.set_ylabel("public leaderboard score")
    ax.grid(axis="x", visible=False)
    heading(fig, "From 0.889 to 0.981 in six days",
            "Each step is a new best on the public leaderboard. The big jumps came from understanding the generators.", 1.05)  # fmt: skip
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.08)
    save(fig, out, "score_timeline")


def identification(results: Path, out: Path) -> None:
    rows = json.loads((results / "identification.json").read_text())
    M = np.full((9, 9), np.nan)
    for i, g in enumerate(GENERATORS):
        for j, h in enumerate(GENERATORS):
            v = [r["auc"] for r in rows if r["host"] == g and r["recipe"] == h]
            M[i, j] = np.mean(v) if v else np.nan
    count = [len({r["table"] for r in rows if r["host"] == g}) for g in GENERATORS]
    fig, ax = plt.subplots(figsize=(9.6, 8.2))
    ax.imshow(M, cmap=BLUES, vmin=0.5, vmax=1, aspect="auto")
    for i in range(9):
        for j in range(9):
            best = j == np.nanargmin(M[i])
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=11 if best else 10,
                    fontweight="bold" if best else "normal", color="white" if M[i, j] < 0.7 else INK)  # fmt: skip
    ax.set_xticks(range(9), [f"{g}  {NAMES[g]}" for g in GENERATORS], rotation=30, ha="right")
    ax.set_yticks(range(9), [f"{g}  ({n} tables)" for g, n in zip(GENERATORS, count)])
    ax.set_xticks(np.arange(-0.5, 9), minor=True)
    ax.set_yticks(np.arange(-0.5, 9), minor=True)
    ax.grid(which="major", visible=False)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)
    ax.set(xlabel="our recipe", ylabel="anonymous generator")
    heading(fig, "Which recipe explains which generator?",
            "AUC of a classifier that tells the labelled fakes from our copies, on the competition tables.\n"
            "0.5 = it can't tell them apart. Bold = the recipe that fits best.", 1.25)  # fmt: skip
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.17)
    save(fig, out, "identification_matrix")


def losses(results: Path, out: Path) -> None:
    data = json.loads((results / "loss_by_generator.json").read_text())["generators"]
    y = np.arange(9)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for off, key, c in ((-0.19, "detection", ORANGE), (0.19, "naming", BLUE)):
        ax.barh(y + off, [1e3 * data[g][key] for g in GENERATORS], height=0.32, color=c, label=key)
    ax.set_yticks(y, [f"{g}  {NAMES[g]}" for g in GENERATORS])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("estimated leaderboard points lost, in thousandths")
    ax.legend(frameon=False, loc="lower right")
    heading(fig, "Naming the generator was the harder half",
            "Estimated loss of the 0.973 submission (25 December), from the model's own probabilities. Single bars are rough.", 1.05)  # fmt: skip
    fig.subplots_adjust(left=0.2, right=0.97, bottom=0.1)
    save(fig, out, "loss_by_generator")


def ablation(results: Path, out: Path) -> None:
    steps = [
        ("values", "Single values"),
        ("links", "+ links"),
        ("borders", "+ borders"),
        ("full", "+ categories"),
    ]
    score = {}
    for key, _ in steps:
        rows = json.loads((results / f"compact_{key}.json").read_text())
        score[key] = [np.nanmean([r[k] for r in rows]) for k in ("detection", "naming")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for k, (ax, title, c) in enumerate(zip(axes, ("Detection", "Naming"), (ORANGE, BLUE))):
        v = [score[key][k] for key, _ in steps]
        ax.hlines(range(len(v)), 0.75, v, color=GRID, lw=2)
        ax.scatter(v, range(len(v)), s=90, color=c, zorder=3)
        for i, x in enumerate(v):
            ax.text(x + 0.005, i, f"{x:.3f}", va="center")
        ax.set_yticks(range(len(v)), [t for _, t in steps])
        ax.set(
            xlim=(0.75, 1),
            xticks=np.arange(0.75, 0.96, 0.05),
            ylim=(len(v) - 0.5, -0.5),
            xlabel="mean AUC over 40 labelled pairs",
        )
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left", fontweight="bold")
    heading(fig, "What each group of clues adds",
            "Compact version in this repository, on the competition tables. The axis starts at 0.75.", 1.2)  # fmt: skip
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.15, wspace=0.08)
    save(fig, out, "compact_ablation")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    p.add_argument("--only", nargs="*")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True)
    todo = {
        "gallery": lambda: gallery(args.out),
        "social": lambda: social(args.out),
        "clues": lambda: clues(args.out),
        "timeline": lambda: timeline(args.results, args.out),
        "identification": lambda: identification(args.results, args.out),
        "losses": lambda: losses(args.results, args.out),
        "ablation": lambda: ablation(args.results, args.out),
    }
    for name in args.only or todo:
        todo[name]()


if __name__ == "__main__":
    main()

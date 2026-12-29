"""Re-create the figure from the published aggregates alone."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .design import ROOT, SPLITS


def main():
    rows = pd.read_csv(ROOT / "results/unified/by_split.csv")
    rows = rows.query("task=='wong' and arm=='full' and model=='rf'")
    d = rows.pivot(index=["split", "split_seed"], columns="metric", values="single_mean")
    r = d.loc["random"].loc[list(SPLITS)]
    s = d.loc["scaffold"].loc[list(SPLITS)]
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": "#1a3547",
            "axes.labelcolor": "#2d4350",
            "xtick.color": "#486172",
            "ytick.color": "#223847",
            "svg.hashsalt": "unified-wong",
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.1))
    fig.subplots_adjust(left=0.086, right=0.974, top=0.73, bottom=0.22, wspace=0.26)
    fig.text(
        0.035,
        0.917,
        "How many distinct scaffolds are represented among the hits?",
        weight="bold",
        size=15,
    )
    fig.text(
        0.035,
        0.848,
        "Morgan + random forest   /   Top 50   /   mean of three fits on each held-out set",
        color="#486172",
        size=10,
    )
    colors = ["#117974", "#bd4f21"]
    for a, data, title, color in zip(ax, [r, s], ["Random holdout", "Scaffold holdout"], colors):
        a.set_title(title, loc="left", fontsize=11, weight="bold", pad=12)
        for y, (_, rec) in enumerate(data.iterrows()):
            x = rec.active_scaffolds
            v = rec.expected_scaffolds_at_hits
            a.plot([x, v], [y, y], lw=2.4, color="#afbec6", zorder=1)
            a.scatter(
                [v], [y], s=91, facecolors="white", edgecolors="#5f7382", linewidth=1.6, zorder=2
            )
            a.scatter([x], [y], s=38, c=color, zorder=3)
            a.text(
                x,
                y - 0.17,
                f"{x:.1f}",
                ha="center",
                va="bottom",
                color=color,
                weight="bold",
                fontsize=9,
            )
            a.text(v, y + 0.17, f"{v:.1f}", ha="center", va="top", color="#5f7382", fontsize=9)
        a.set(
            yticks=np.arange(3),
            yticklabels=[f"Seed {i}" for i in SPLITS],
            ylim=(2.54, -0.52),
            xlim=(0, 27),
            xticks=np.arange(0, 26, 5),
        )
        a.set_axisbelow(True)
        a.grid(axis="x", color="#e3e9eb", lw=1)
        a.tick_params(length=0, pad=6)
        for side in a.spines.values():
            side.set_visible(False)
    fig.text(0.035, 0.064, "Filled dot   Observed non-empty scaffolds", fontsize=9.5, weight="bold")
    fig.text(
        0.397,
        0.064,
        "Open circle   Expected count at the same number of hits from this test set",
        fontsize=9.2,
        color="#526979",
    )
    out = ROOT / "figures" / "fig6_active_coverage.svg"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()

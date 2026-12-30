"""Re-create the figure from the published aggregates alone."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .design import ROOT, SPLITS


def main():
    rows = pd.read_csv(ROOT / "results/unified/by_split.csv")
    rows = rows.query("task=='wong' and arm=='full'")
    d = rows.pivot(index=["split", "split_seed", "model"], columns="metric", values="single_mean")
    order = pd.MultiIndex.from_product([SPLITS, ["gnn", "rf"]])
    r = d.loc["random"].loc[order]
    s = d.loc["scaffold"].loc[order]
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
    fig, ax = plt.subplots(1, 2, figsize=(12.7, 6.4))
    fig.subplots_adjust(left=0.153, right=0.978, top=0.805, bottom=0.146, wspace=0.47)
    fig.text(
        0.035,
        0.939,
        "How many distinct scaffolds are represented among the hits?",
        weight="bold",
        size=15,
    )
    fig.text(
        0.035,
        0.883,
        "Top 50   /   distinct non-empty scaffolds among test-set positives   /   mean of three fits per model and split",
        color="#486172",
        size=10,
    )
    colors = ["#117974", "#bd4f21"]
    for a, data, title, color in zip(ax, [r, s], ["Random holdout", "Scaffold holdout"], colors):
        a.set_title(title, loc="left", fontsize=11, weight="bold", pad=12)
        for line in [1.53, 3.53]:
            a.axhline(line, color="#f0f3f5", lw=1.5, zorder=0)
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
            yticks=np.arange(6),
            yticklabels=[f"Seed {i}    {m}" for i in SPLITS for m in ["D-MPNN", "Morgan+RF"]],
            ylim=(5.55, -0.58),
            xlim=(0, 27),
            xticks=np.arange(0, 26, 5),
        )
        a.set_axisbelow(True)
        a.grid(axis="x", color="#e3e9eb", lw=1)
        a.tick_params(length=0, pad=6)
        for side in a.spines.values():
            side.set_visible(False)
    fig.text(0.035, 0.04, "Filled dot   Observed non-empty scaffolds", fontsize=9.5, weight="bold")
    fig.text(
        0.425,
        0.04,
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
